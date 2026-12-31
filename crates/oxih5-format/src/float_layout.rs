//! Floating-point numbers that are not laid out as IEEE 754 has them.
//!
//! A datatype message says where sign, exponent and mantissa are, and the
//! exponent's bias. Most files have the layouts that processors use; others
//! move or shorten the parts to save space.
//!
//! libhdf5 2.0 differs in two cases. It reads numbers without a normalized
//! mantissa whose exponent field is zero as half of what it has written, and
//! refuses the "most significant bit set" normalization; here the first are read
//! as they were written, and the second as having their leading one stored.

/// Where the parts of a floating-point number are, in bits from the lowest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FloatLayout {
    sign: u32,
    exponent: (u32, u32),
    mantissa: (u32, u32),
    bias: u32,
    /// The leading one of the mantissa is not stored.
    implied: bool,
}

/// What a number is, in a form that all layouts have in common.
enum Value {
    /// `significand * 2^scale`
    Finite {
        significand: u128,
        scale: i64,
    },
    Infinite,
    /// The mantissa without its leading one, aligned to the highest bit.
    NotANumber(u64),
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

impl FloatLayout {
    /// The layout that numbers of this many bytes are expected to have.
    pub(crate) fn ieee(size: usize) -> Option<Self> {
        let (exponent, mantissa) = match size {
            2 => (5, 10),
            4 => (8, 23),
            8 => (11, 52),
            _ => return None,
        };
        Some(Self {
            sign: exponent + mantissa,
            exponent: (mantissa, exponent),
            mantissa: (0, mantissa),
            bias: (1 << (exponent - 1)) - 1,
            implied: true,
        })
    }

    /// Take the layout from a floating-point datatype message, for a type of
    /// `size` bytes. `None` when the parts do not fit or are of no use.
    pub(crate) fn parse(message: &[u8], size: usize) -> Option<Self> {
        let p = message.get(12..20)?;
        let part = |at: usize| (u32::from(p[at]), u32::from(p[at + 1]));
        let layout = Self {
            sign: u32::from(message[2]),
            exponent: part(0),
            mantissa: part(2),
            bias: u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            implied: (message[1] >> 4) & 3 == 2,
        };
        let bits = u32::try_from(size).ok()?.checked_mul(8)?;
        let inside = |(at, len): (u32, u32)| len > 0 && at + len <= bits;
        (bits <= 64
            && layout.sign < bits
            && inside(layout.exponent)
            && inside(layout.mantissa)
            && layout.exponent.1 <= 32)
            .then_some(layout)
    }

    /// Bits of the mantissa after its leading one.
    fn fraction(&self) -> u32 {
        self.mantissa.1 - u32::from(!self.implied)
    }

    /// The scale of the numbers with an exponent field of `exponent`.
    fn scale(&self, exponent: u64) -> i64 {
        exponent.max(1) as i64 - i64::from(self.bias) - i64::from(self.fraction())
    }

    fn read(&self, bits: u64) -> Value {
        let part = |(at, len): (u32, u32)| (bits >> at) & mask(len);
        let (exponent, mantissa) = (part(self.exponent), part(self.mantissa));
        if exponent == mask(self.exponent.1) {
            let fraction = mantissa & mask(self.fraction());
            return match self.fraction() {
                0 => Value::Infinite,
                _ if fraction == 0 => Value::Infinite,
                len => Value::NotANumber(fraction << (64 - len)),
            };
        }
        let leading = u128::from(self.implied && exponent > 0) << self.fraction();
        Value::Finite {
            significand: leading + u128::from(mantissa),
            scale: self.scale(exponent),
        }
    }

    /// `None` when this layout does not have the number.
    fn write(&self, value: Value) -> Option<u64> {
        let len = self.fraction();
        let largest = mask(self.exponent.1);
        let (exponent, mantissa) = match value {
            Value::Infinite => (largest, 0),
            Value::NotANumber(payload) => {
                let kept = payload.checked_shr(64 - len).unwrap_or(0);
                // Zero would be infinity.
                let quiet = 1u64.checked_shl(len.checked_sub(1)?)?;
                (largest, if kept == 0 { quiet } else { kept })
            }
            Value::Finite { significand: 0, .. } => (0, 0),
            Value::Finite { significand, scale } => {
                let highest = i64::from(127 - significand.leading_zeros());
                // Below an exponent field of 1, numbers have fewer digits.
                let field = (scale + highest + i64::from(self.bias)).max(1);
                if field >= largest as i64 {
                    return None;
                }
                let shift = scale - self.scale(field as u64);
                let digits = if shift >= 0 {
                    significand << shift
                } else {
                    let dropped = u32::try_from(-shift).ok().filter(|&n| n < 128)?;
                    if significand.trailing_zeros() < dropped {
                        return None;
                    }
                    significand >> dropped
                };
                let leading = digits >> len != 0;
                let kept = if self.implied {
                    digits as u64 & mask(len)
                } else {
                    digits as u64
                };
                (if leading { field as u64 } else { 0 }, kept)
            }
        };
        let leading = if self.implied || exponent != largest {
            0
        } else {
            1u64.checked_shl(len)?
        };
        Some(exponent << self.exponent.0 | (mantissa | leading) << self.mantissa.0)
    }

    /// The bits of the same number in another layout, or `None` when it does
    /// not have that number.
    pub(crate) fn convert(&self, bits: u64, to: &Self) -> Option<u64> {
        let negative = (bits >> self.sign) & 1;
        Some(to.write(self.read(bits))? | negative << to.sign)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ieee(size: usize) -> FloatLayout {
        FloatLayout::ieee(size).expect("size")
    }

    #[test]
    fn conversions_agree_with_the_processor() {
        let (single, double) = (ieee(4), ieee(8));
        let special = [
            0u32,
            1,
            0x007F_FFFF,
            0x0080_0000,
            0x7F7F_FFFF,
            0x7F80_0000,
            0x3F80_0000,
        ];
        let spread = (0..200_000u32).map(|i| i.wrapping_mul(0x9E37_79B1));
        for bits in special.into_iter().chain(spread) {
            for bits in [bits, bits | 1 << 31] {
                let x = f32::from_bits(bits);
                let wide = single.convert(bits.into(), &double).expect("fits");
                let back = double.convert(wide, &single).expect("fits");
                assert_eq!(back, u64::from(bits), "{x}");
                if !x.is_nan() {
                    assert_eq!(wide, f64::from(x).to_bits(), "{x}");
                }
            }
        }
        for x in [0.1f64, 1e39, 1e-46, f64::MAX, 5e-324, 1.0 + f64::EPSILON] {
            assert_eq!(double.convert(x.to_bits(), &single), None, "{x}");
        }
        for x in [1.5f64, -65504.0, 2.0f64.powi(-24)] {
            let half = double.convert(x.to_bits(), &ieee(2)).expect("fits");
            assert_eq!(oxih5_core::f16_to_f32(half as u16), x as f32);
        }
        assert_eq!(double.convert(65505f64.to_bits(), &ieee(2)), None);
    }

    /// Other places, another bias, and a leading one that is stored.
    #[test]
    fn unusual_layouts_go_both_ways() {
        let single = ieee(4);
        let moved = FloatLayout {
            sign: 0,
            exponent: (1, 9),
            mantissa: (10, 22),
            bias: 200,
            implied: true,
        };
        let explicit = FloatLayout {
            sign: 40,
            exponent: (30, 10),
            mantissa: (0, 24),
            bias: 511,
            implied: false,
        };
        for x in [
            0.0f32,
            -0.0,
            1.5,
            -2.0,
            0.25,
            1e6,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            for layout in [moved, explicit] {
                let bits = single.convert(x.to_bits().into(), &layout).expect("fits");
                assert_eq!(
                    layout.convert(bits, &single),
                    Some(x.to_bits().into()),
                    "{x}"
                );
            }
        }
        let one = single.convert(1f32.to_bits().into(), &explicit);
        assert_eq!(one, Some(511 << 30 | 1 << 23));
        let nan = single.convert(f32::NAN.to_bits().into(), &moved);
        let back = moved.convert(nan.expect("fits"), &single).expect("fits");
        assert!(f32::from_bits(back as u32).is_nan());
    }
}
