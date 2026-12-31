//! Conversion of values from one datatype to another.

use oxih5_core::{f16_to_f32, f32_to_f16, ByteOrder, Dtype, OxiH5Error};

/// A number on its way from one type to another.
#[derive(Clone, Copy)]
enum Number {
    Int(i128),
    Float(f64),
}

/// `data`, whose elements are of type `from`, as elements of type `to`.
///
/// Integers and floats convert into one another as in libhdf5: a value that the
/// new type cannot hold becomes the nearest that it can, and a float loses its
/// fraction. Fixed-length strings are cut or padded.
///
/// # Errors
///
/// [`OxiH5Error::NotImplemented`] for any other pair of different types.
pub(crate) fn convert(data: Vec<u8>, from: &Dtype, to: &Dtype) -> Result<Vec<u8>, OxiH5Error> {
    if from == to {
        return Ok(data);
    }
    let unsupported = || OxiH5Error::NotImplemented(format!("converting {from} to {to}"));
    let (Some(width), Some(new_width)) = (from.stored_size(), to.stored_size()) else {
        return Err(unsupported());
    };
    if width == 0 || new_width == 0 {
        return Err(unsupported());
    }
    let mut out = vec![0; data.len() / width * new_width];
    let pairs = data
        .chunks_exact(width)
        .zip(out.chunks_exact_mut(new_width));
    match (from, to) {
        (
            Dtype::String {
                fixed_len: Some(_), ..
            },
            Dtype::String {
                fixed_len: Some(_), ..
            },
        ) => {
            let n = width.min(new_width);
            for (old, new) in pairs {
                new[..n].copy_from_slice(&old[..n]);
            }
        }
        (Dtype::Int { .. } | Dtype::Float { .. }, Dtype::Int { .. } | Dtype::Float { .. }) => {
            for (old, new) in pairs {
                load(old, from)
                    .and_then(|number| store(number, new, to))
                    .ok_or_else(unsupported)?;
            }
        }
        _ => return Err(unsupported()),
    }
    Ok(out)
}

fn load(bytes: &[u8], dtype: &Dtype) -> Option<Number> {
    let bits = |order: &ByteOrder| {
        let fold = |acc: u128, &b: &u8| (acc << 8) | u128::from(b);
        match order {
            ByteOrder::Little => bytes.iter().rev().fold(0, fold),
            ByteOrder::Big => bytes.iter().fold(0, fold),
        }
    };
    match dtype {
        Dtype::Int {
            size: 1..=8,
            signed,
            order,
        } => {
            let bits = bits(order);
            let unused = 128 - bytes.len() * 8;
            Some(Number::Int(if *signed {
                ((bits << unused) as i128) >> unused
            } else {
                bits as i128
            }))
        }
        Dtype::Float { size, order } => Some(Number::Float(match size {
            2 => f16_to_f32(bits(order) as u16).into(),
            4 => f32::from_bits(bits(order) as u32).into(),
            8 => f64::from_bits(bits(order) as u64),
            _ => return None,
        })),
        _ => None,
    }
}

fn store(number: Number, out: &mut [u8], dtype: &Dtype) -> Option<()> {
    let (bits, order) = match dtype {
        Dtype::Int {
            size: size @ 1..=8,
            signed,
            order,
        } => {
            let (low, high) = if *signed {
                let half = 1i128 << (size * 8 - 1);
                (-half, half - 1)
            } else {
                (0, (1i128 << (size * 8)) - 1)
            };
            let value = match number {
                Number::Int(i) => i,
                // `as` keeps the integral part and stops at the ends.
                Number::Float(f) => f as i128,
            };
            (value.clamp(low, high) as u128, order)
        }
        Dtype::Float { size, order } => {
            let value = match number {
                Number::Int(i) => i as f64,
                Number::Float(f) => f,
            };
            let bits = match (size, number) {
                // Straight from the integer, because rounding twice can differ.
                (4, Number::Int(i)) => (i as f32).to_bits().into(),
                (2, _) => f32_to_f16(value as f32).into(),
                (4, _) => (value as f32).to_bits().into(),
                (8, _) => value.to_bits().into(),
                _ => return None,
            };
            (bits, order)
        }
        _ => return None,
    };
    let len = out.len();
    match order {
        ByteOrder::Little => out.copy_from_slice(&bits.to_le_bytes()[..len]),
        ByteOrder::Big => out.copy_from_slice(&bits.to_be_bytes()[16 - len..]),
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn int(size: usize, signed: bool, order: ByteOrder) -> Dtype {
        Dtype::Int {
            size,
            signed,
            order,
        }
    }

    #[test]
    fn numbers_convert_and_stop_at_the_ends_of_the_new_type() {
        let from = int(4, true, ByteOrder::Big);
        let data: Vec<u8> = [-300i32, 7, 70000]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        let to = int(1, true, ByteOrder::Little);
        assert_eq!(
            convert(data.clone(), &from, &to).expect("int"),
            [0x80, 7, 0x7F]
        );
        let to = int(2, false, ByteOrder::Little);
        assert_eq!(
            convert(data.clone(), &from, &to).expect("int"),
            [0, 0, 7, 0, 0xFF, 0xFF]
        );

        let float = Dtype::Float {
            size: 8,
            order: ByteOrder::Little,
        };
        let floats = convert(data, &from, &float).expect("float");
        assert_eq!(floats[..8], (-300f64).to_le_bytes());
        let data = [-1.9f64, 2.9, 1e30]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let to = int(2, true, ByteOrder::Little);
        assert_eq!(
            convert(data, &float, &to).expect("int"),
            [0xFF, 0xFF, 2, 0, 0xFF, 0x7F]
        );
    }

    #[test]
    fn unlike_types_are_an_error() {
        let to = Dtype::Opaque {
            size: 4,
            tag: String::new(),
        };
        assert!(convert(vec![0; 4], &int(4, true, ByteOrder::Little), &to).is_err());
    }
}
