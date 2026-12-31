//! The scale-offset filter (id 6): each chunk stored as its minimum and the
//! differences from it, in as few bits as the largest difference needs.
//!
//! Floating-point values are first scaled by a power of ten and rounded to
//! integers ("D-scaling"), so the filter loses precision for them.
//!
//! A chunk is `bits (4) + 8 (1) + minimum (8) + unused (8)`, then the packed
//! differences.

use crate::bitstream::{BitReader, BitWriter};
use oxih5_core::OxiH5Error;

const HEADER_LEN: usize = 21;
/// Number of parameters, of which the last ten are unused.
const PARAMETERS: usize = 20;

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("scaleoffset: {what}"))
}

/// The filter's parameters.
#[derive(Debug, Clone, Copy)]
struct Params {
    /// Decimal digits kept of a float, or bits per integer (0: as needed).
    factor: i32,
    count: usize,
    float: bool,
    signed: bool,
    size: usize,
    big_endian: bool,
    /// The fill value's bits. Elements equal to it are stored as "all ones".
    fill: Option<u64>,
}

impl Params {
    fn parse(params: &[u32]) -> Result<Self, OxiH5Error> {
        let &[kind, factor, count, class, size, sign, order, has_fill, ref fill @ ..] = params
        else {
            return Err(bad(format!("{} parameters", params.len())));
        };
        let float = class == 1;
        let known = matches!((kind, class, size), (0, 1, 4 | 8) | (2, 0, 1 | 2 | 4 | 8));
        if !known {
            return Err(OxiH5Error::UnsupportedFilter(format!(
                "scaleoffset: method {kind} for class {class} of {size} bytes"
            )));
        }
        let word = |at: usize| u64::from(fill.get(at).copied().unwrap_or(0));
        Ok(Self {
            factor: factor as i32,
            count: count as usize,
            float,
            signed: sign == 1,
            size: size as usize,
            big_endian: order == 1,
            fill: (has_fill == 1).then(|| (word(0) | word(1) << 32) & ones(size as usize * 8)),
        })
    }

    fn load(&self, element: &[u8]) -> u64 {
        let fold = |acc: u64, &b: &u8| (acc << 8) | u64::from(b);
        if self.big_endian {
            element.iter().fold(0, fold)
        } else {
            element.iter().rev().fold(0, fold)
        }
    }

    fn store(&self, value: u64, element: &mut [u8]) {
        if self.big_endian {
            element.copy_from_slice(&value.to_be_bytes()[8 - self.size..]);
        } else {
            element.copy_from_slice(&value.to_le_bytes()[..self.size]);
        }
    }

    /// An integer's bits as a number whose order is that of the integers.
    fn ordered(&self, bits: u64) -> i128 {
        if self.signed {
            let unused = 64 - self.size * 8;
            i128::from(((bits << unused) as i64) >> unused)
        } else {
            i128::from(bits)
        }
    }

    /// `difference / 10^factor + minimum` in the element's own precision.
    fn unscale(&self, difference: u64, minimum: u64) -> u64 {
        if self.size == 4 {
            let scale = 10f32.powf(self.factor as f32);
            let value = difference as u32 as i32 as f32 / scale + f32::from_bits(minimum as u32);
            u64::from(value.to_bits())
        } else {
            let scale = 10f64.powf(f64::from(self.factor));
            (difference as i64 as f64 / scale + f64::from_bits(minimum)).to_bits()
        }
    }

    /// Whether every integer keeps all its bits. The filter then does nothing:
    /// the chunk is stored as it is, without a header.
    fn is_raw(&self) -> bool {
        !self.float && i64::from(self.factor) == self.size as i64 * 8
    }
}

/// A number with the lowest `bits` bits set.
fn ones(bits: usize) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

/// Undo the filter. `limit` is the size the result cannot exceed.
pub(crate) fn decode(
    data: &[u8],
    params: &[u32],
    limit: Option<usize>,
) -> Result<Vec<u8>, OxiH5Error> {
    let p = Params::parse(params)?;
    if p.is_raw() {
        return Ok(data.to_vec());
    }
    let header = data
        .get(..HEADER_LEN)
        .ok_or_else(|| bad(format!("chunk of {} bytes", data.len())))?;
    let packed = &data[HEADER_LEN..];
    let bits = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let width = usize::from(header[4]).min(8);
    let minimum = header[5..5 + width]
        .iter()
        .rev()
        .fold(0u64, |acc, &b| (acc << 8) | u64::from(b));
    if bits > p.size * 8 {
        return Err(bad(format!("{bits} bits for {} bytes", p.size)));
    }

    let len = crate::limits::byte_len(&[p.count as u64], p.size)?;
    // Nothing to gain: the data itself. That is less than a chunk when another
    // filter has packed it before, which this one takes no notice of.
    if bits == p.size * 8 && packed.len() < len && !p.big_endian {
        crate::limits::check(packed.len(), limit)?;
        return Ok(packed.to_vec());
    }
    if len / p.size * bits > packed.len().saturating_mul(8) {
        return Err(bad(format!(
            "{} elements of {bits} bits do not fit into {} bytes",
            p.count,
            packed.len()
        )));
    }
    let mut out = crate::limits::alloc_filled(len, None, limit)?;
    if bits == p.size * 8 {
        // Nothing to gain: the elements themselves, in little-endian order.
        for (element, stored) in out
            .chunks_exact_mut(p.size)
            .zip(packed.chunks_exact(p.size))
        {
            element.copy_from_slice(stored);
            if p.big_endian {
                element.reverse();
            }
        }
        return Ok(out);
    }

    let mut stream = BitReader::new(packed);
    for element in out.chunks_exact_mut(p.size) {
        let difference = stream.read(bits).ok_or_else(|| bad("data ends early"))? as u64;
        let value = match p.fill {
            Some(fill) if difference == ones(bits) => fill,
            _ if p.float => p.unscale(difference, minimum),
            _ => difference.wrapping_add(minimum),
        };
        p.store(value, element);
    }
    Ok(out)
}

/// The element type that a chunk is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    /// An integer.
    Integer {
        /// Bytes: 1, 2, 4 or 8.
        size: usize,
        /// Whether it has a sign.
        signed: bool,
        /// Whether the most significant byte comes first.
        big_endian: bool,
    },
    /// An IEEE 754 number.
    Float {
        /// Bytes: 4 or 8.
        size: usize,
        /// Whether the most significant byte comes first.
        big_endian: bool,
    },
}

/// The filter's parameters for chunks of `count` elements, as libhdf5 derives
/// them from the datatype and the fill value.
///
/// `factor` is the number of decimal digits kept of a float, or the bits per
/// integer (0: as many as each chunk needs). `fill` is the fill value as the
/// dataset stores it, `None` for the default, zero.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the element size is not possible, when `factor`
/// is more than the element has bits or digits, or when `fill` is not one
/// element.
pub fn client_data(
    element: Element,
    factor: u32,
    count: usize,
    fill: Option<&[u8]>,
) -> Result<Vec<u32>, OxiH5Error> {
    let (method, class, size, signed, big_endian, most) = match element {
        Element::Integer {
            size,
            signed,
            big_endian,
        } if matches!(size, 1 | 2 | 4 | 8) => (2, 0, size, signed, big_endian, size as u32 * 8),
        Element::Float {
            size: 4,
            big_endian,
        } => (0, 1, 4, false, big_endian, f32::MAX_10_EXP as u32),
        Element::Float {
            size: 8,
            big_endian,
        } => (0, 1, 8, false, big_endian, f64::MAX_10_EXP as u32),
        other => return Err(bad(format!("no way to store {other:?}"))),
    };
    if factor > most {
        return Err(bad(format!(
            "factor {factor} is over the {most} that the elements allow"
        )));
    }
    let count = u32::try_from(count).map_err(|_| bad(format!("{count} elements in a chunk")))?;
    let mut value = [0u8; 8];
    if let Some(fill) = fill {
        if fill.len() != size {
            return Err(bad(format!("fill value of {} bytes", fill.len())));
        }
        value[..size].copy_from_slice(fill);
        if big_endian {
            value[..size].reverse();
        }
    }
    let value = u64::from_le_bytes(value);
    let mut out = vec![0; PARAMETERS];
    out[..10].copy_from_slice(&[
        method,
        factor,
        count,
        class,
        size as u32,
        signed.into(),
        big_endian.into(),
        1,
        value as u32,
        (value >> 32) as u32,
    ]);
    Ok(out)
}

/// Apply the filter to a whole chunk.
///
/// The result has the bytes that libhdf5 writes, with two exceptions. A chunk
/// with a NaN is stored without scaling, whereas libhdf5 stores some number in
/// its place. And where a scaled float is halfway between two integers up to
/// rounding errors, a libhdf5 whose compiler fuses multiplications and
/// subtractions can choose the other one.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when `data` is not the number of elements that the
/// parameters state.
pub fn encode(data: &[u8], params: &[u32]) -> Result<Vec<u8>, OxiH5Error> {
    let p = Params::parse(params)?;
    if p.count.checked_mul(p.size) != Some(data.len()) {
        return Err(bad(format!(
            "{} bytes for {} elements",
            data.len(),
            p.count
        )));
    }
    if p.is_raw() {
        return Ok(data.to_vec());
    }
    let elements: Vec<u64> = data.chunks_exact(p.size).map(|e| p.load(e)).collect();
    let plan = match (p.float, p.size) {
        (false, _) => plan_integers(&p, &elements)?,
        (true, 4) => plan_f32(&p, &elements),
        (true, _) => plan_f64(&p, &elements),
    };

    let mut out = Vec::with_capacity(HEADER_LEN + data.len());
    out.extend_from_slice(&(plan.bits as u32).to_le_bytes());
    out.push(8);
    out.extend_from_slice(&plan.minimum.to_le_bytes());
    out.resize(HEADER_LEN, 0);
    match plan.differences {
        Some(differences) => {
            let mut stream = BitWriter::default();
            for difference in differences {
                stream.write(difference.into(), plan.bits);
            }
            out.extend(stream.finish());
            // libhdf5 allocates one byte more than whole bytes need.
            out.resize(HEADER_LEN + p.count * plan.bits / 8 + 1, 0);
        }
        None => {
            for element in elements {
                out.extend_from_slice(&element.to_le_bytes()[..p.size]);
            }
        }
    }
    Ok(out)
}

/// How a chunk is stored.
struct Plan {
    /// Bits per element.
    bits: usize,
    /// The minimum's bits.
    minimum: u64,
    /// `None` when the elements themselves are stored.
    differences: Option<Vec<u64>>,
}

impl Plan {
    fn whole(p: &Params, minimum: u64) -> Self {
        Self {
            bits: p.size * 8,
            minimum,
            differences: None,
        }
    }
}

/// Bits that keep every difference up to `largest` apart from "all ones", which
/// stands for the fill value when there is one.
fn bits_for(largest: u64, has_fill: bool) -> usize {
    let codes = u128::from(largest) + u128::from(has_fill);
    (128 - codes.leading_zeros()) as usize
}

fn plan_integers(p: &Params, elements: &[u64]) -> Result<Plan, OxiH5Error> {
    let is_fill = |e: u64| p.fill == Some(e);
    let values = || {
        elements
            .iter()
            .filter(|&&e| !is_fill(e))
            .map(|&e| p.ordered(e))
    };
    let (minimum, maximum) = (values().min().unwrap_or(0), values().max().unwrap_or(0));
    let full = p.size * 8;
    let bits = if p.factor == 0 {
        let range = (maximum - minimum) as u64;
        if range > ones(full) - 2 {
            return Ok(Plan::whole(p, 0));
        }
        bits_for(range, p.fill.is_some())
    } else {
        usize::try_from(p.factor)
            .ok()
            .filter(|&bits| bits < full)
            .ok_or_else(|| bad(format!("{} bits for {} bytes", p.factor, p.size)))?
    };
    if bits >= full {
        return Ok(Plan::whole(p, minimum as u64));
    }
    let differences = elements
        .iter()
        .map(|&e| {
            if is_fill(e) {
                ones(bits)
            } else {
                (p.ordered(e) - minimum) as u64 & ones(bits)
            }
        })
        .collect();
    Ok(Plan {
        bits,
        minimum: minimum as u64,
        differences: Some(differences),
    })
}

/// The plan for floats of one size, computed in that size as libhdf5 does.
macro_rules! plan_floats {
    ($name:ident, $float:ty, $bits:ty, $int:ty) => {
        fn $name(p: &Params, elements: &[u64]) -> Plan {
            let number = |e: u64| <$float>::from_bits(e as $bits);
            let scale = (10.0 as $float).powf(p.factor as $float);
            let close = (10.0 as $float).powf(-(p.factor as $float));
            let fill = p.fill.map(number);
            // The fill value is what agrees with it in the digits that are kept.
            let is_fill =
                |x: $float| fill.is_some_and(|f| (x - f).abs() < close || f.is_nan() && x.is_nan());
            let mut limits: Option<($float, $float)> = None;
            for x in elements.iter().map(|&e| number(e)).filter(|&x| !is_fill(x)) {
                if x.is_nan() {
                    return Plan::whole(p, 0);
                }
                let (min, max) = limits.get_or_insert((x, x));
                if x < *min {
                    *min = x;
                }
                if x > *max {
                    *max = x;
                }
            }
            let (min, max) = limits.unwrap_or((0.0, 0.0));
            let range = (max * scale - min * scale).round();
            // Differences are read back as signed integers.
            let most = (2.0 as $float).powi(<$int>::BITS as i32 - 1);
            if range > most || range.is_nan() {
                return Plan::whole(p, 0);
            }
            let minimum = min.to_bits().into();
            let bits = bits_for(range as u64, p.fill.is_some());
            if range == most || bits >= p.size * 8 {
                return Plan::whole(p, minimum);
            }
            let differences = elements
                .iter()
                .map(|&e| match number(e) {
                    x if is_fill(x) => ones(bits),
                    x => (x * scale - min * scale).round() as u64,
                })
                .collect();
            Plan {
                bits,
                minimum,
                differences: Some(differences),
            }
        }
    };
}

plan_floats!(plan_f32, f32, u32, i32);
plan_floats!(plan_f64, f64, u64, i64);

#[cfg(test)]
mod tests {
    use super::*;

    fn params(kind: u32, factor: u32, class: u32, size: u32, sign: u32, fill: &[u32]) -> Vec<u32> {
        let mut p = vec![
            kind,
            factor,
            6,
            class,
            size,
            sign,
            0,
            u32::from(!fill.is_empty()),
        ];
        p.extend_from_slice(fill);
        p
    }

    fn round_trip(data: &[u8], p: &[u32]) -> (usize, Vec<u8>) {
        let stored = encode(data, p).expect("encode");
        (
            stored[0].into(),
            decode(&stored, p, Some(data.len())).expect("decode"),
        )
    }

    /// Chunks that libhdf5 2.0.0 wrote: element, factor, fill value, data, bits,
    /// minimum, stored differences.
    #[test]
    fn chunks_have_the_bytes_of_libhdf5() {
        let int = |size, signed, big_endian| Element::Integer {
            size,
            signed,
            big_endian,
        };
        let float = |size, big_endian| Element::Float { size, big_endian };
        let i16s = |v: &[i16], be: bool| -> Vec<u8> {
            let each = |x: &i16| if be { x.to_be_bytes() } else { x.to_le_bytes() };
            v.iter().flat_map(each).collect()
        };
        let row: Vec<i16> = (100..110).collect();
        let quarters = [1.25f32, 2.5, -3.75, 0.0];
        let le: Vec<u8> = quarters.iter().flat_map(|x| x.to_le_bytes()).collect();
        let be: Vec<u8> = quarters.iter().flat_map(|x| x.to_be_bytes()).collect();
        let doubles: Vec<u8> = quarters
            .iter()
            .flat_map(|&x| f64::from(x).to_le_bytes())
            .collect();
        let huge: Vec<u8> = [1.25f32, 1e30]
            .iter()
            .flat_map(|x| x.to_be_bytes())
            .collect();
        let huge_stored: Vec<u8> = [1.25f32, 1e30]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let extremes = [i16::MIN, i16::MAX, 5, 6];
        type Case<'a> = (Element, u32, Option<Vec<u8>>, Vec<u8>, u8, u64, &'a [u8]);
        let cases: Vec<Case> = vec![
            (
                int(2, true, false),
                0,
                None,
                i16s(&row, false),
                4,
                100,
                &[0x01, 0x23, 0x45, 0x67, 0x89, 0],
            ),
            (
                int(2, true, true),
                0,
                Some(vec![0, 103]),
                i16s(&row, true),
                4,
                100,
                &[0x01, 0x2f, 0x45, 0x67, 0x89, 0],
            ),
            (
                int(2, true, true),
                0,
                None,
                i16s(&extremes, true),
                16,
                0,
                &[0, 0x80, 0xff, 0x7f, 5, 0, 6, 0],
            ),
            // As many bits as the element has, but found by counting them.
            (
                int(1, false, false),
                0,
                None,
                vec![10, 210, 11, 200],
                8,
                10,
                &[10, 210, 11, 200],
            ),
            (int(1, false, false), 0, None, vec![0; 3], 1, 0, &[0xe0]),
            (int(1, false, false), 0, None, vec![7; 3], 1, 7, &[0]),
            (
                int(4, true, false),
                3,
                None,
                [1, 2, 30]
                    .iter()
                    .flat_map(|x: &i32| x.to_le_bytes())
                    .collect(),
                3,
                1,
                &[0x06, 0x80],
            ),
            (
                float(4, false),
                2,
                None,
                le,
                10,
                0xc070_0000,
                &[0x7d, 0x27, 0x10, 0x03, 0xff, 0],
            ),
            (
                float(4, true),
                2,
                Some(2.5f32.to_be_bytes().to_vec()),
                be,
                9,
                0xc070_0000,
                &[0xfa, 0x7f, 0xc0, 0x17, 0x70],
            ),
            (
                float(8, false),
                2,
                None,
                doubles,
                10,
                0xc00e_0000_0000_0000,
                &[0x7d, 0x27, 0x10, 0x03, 0xff, 0],
            ),
            (float(4, true), 2, None, huge, 32, 0, &huge_stored),
        ];
        for (element, factor, fill, data, bits, minimum, stored) in cases {
            let size = match element {
                Element::Integer { size, .. } | Element::Float { size, .. } => size,
            };
            let params = client_data(element, factor, data.len() / size, fill.as_deref())
                .expect("parameters");
            let mut chunk = vec![bits, 0, 0, 0, 8];
            chunk.extend_from_slice(&minimum.to_le_bytes());
            chunk.resize(HEADER_LEN, 0);
            chunk.extend_from_slice(stored);
            let what = format!("{element:?} {factor}");
            assert_eq!(encode(&data, &params).expect("encode"), chunk, "{what}");
            let back = decode(&chunk, &params, Some(data.len())).expect("decode");
            // Three bits are too few for the last number.
            assert_eq!(back == data, factor != 3, "{what}");
        }
        assert_eq!(
            client_data(int(8, true, true), 0, 3, Some(&(-7i64).to_be_bytes())).expect("i64"),
            [
                2,
                0,
                3,
                0,
                8,
                1,
                1,
                1,
                0xffff_fff9,
                0xffff_ffff,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0
            ]
        );
    }

    /// With the elements' own number of bits, libhdf5 stores the chunk as it is.
    #[test]
    fn all_bits_are_stored_without_a_header() {
        let data = [0, 0, 0, 1, 0, 0, 0, 2];
        let element = Element::Integer {
            size: 4,
            signed: true,
            big_endian: true,
        };
        let params = client_data(element, 32, 2, None).expect("parameters");
        assert_eq!(encode(&data, &params).expect("encode"), data);
        assert_eq!(decode(&data, &params, Some(8)).expect("decode"), data);
    }

    #[test]
    fn parameters_that_are_not_possible_are_errors() {
        let int = Element::Integer {
            size: 2,
            signed: true,
            big_endian: false,
        };
        let float = |size| Element::Float {
            size,
            big_endian: false,
        };
        assert!(client_data(int, 16, 1, None).is_ok());
        assert!(client_data(int, 17, 1, None).is_err());
        assert!(client_data(int, 0, 1, Some(&[1])).is_err());
        assert!(client_data(float(2), 0, 1, None).is_err());
        assert!(client_data(float(4), 38, 1, None).is_ok());
        assert!(client_data(float(4), 39, 1, None).is_err());
        assert!(client_data(float(8), 309, 1, None).is_err());
    }

    #[test]
    fn integers_round_trip_in_the_bits_their_range_needs() {
        let bytes = |v: [i16; 6]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        for (values, fill, bits) in [
            ([-3, 0, 4, 1, 2, 3], None, 3),
            ([-3, 0, 4, 1, 2, 3], Some(9), 4),
            ([-3, 0, 4, 99, 2, 3], Some(99), 4),
            ([5; 6], None, 0),
            ([5; 6], Some(5), 1),
            ([i16::MIN, i16::MAX, 0, 1, 2, 3], None, 16),
        ] {
            let fill: Vec<u32> = fill.into_iter().collect();
            let data = bytes(values);
            let got = round_trip(&data, &params(2, 0, 0, 2, 1, &fill));
            assert_eq!(got, (bits, data), "{values:?} {fill:?}");
        }
    }

    #[test]
    fn floats_keep_the_digits_asked_for() {
        let values = [1.234f64, -5.678, 0.0, 99.999, 1e3, -9.5];
        let data: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fill = (-9.5f64).to_bits();
        let fill = [fill as u32, (fill >> 32) as u32];
        for fill in [&[][..], &fill] {
            let (_, got) = round_trip(&data, &params(0, 2, 1, 8, 1, fill));
            for (want, got) in values.iter().zip(got.chunks_exact(8)) {
                let got = f64::from_le_bytes(got.try_into().expect("eight bytes"));
                assert!((want - got).abs() <= 0.0101, "{want} {got}");
            }
        }
        let nan = f64::NAN.to_le_bytes().repeat(6);
        assert_eq!(round_trip(&nan, &params(0, 2, 1, 8, 1, &[])).1, nan);
    }

    #[test]
    fn damaged_chunks_are_errors() {
        let p = params(2, 0, 0, 4, 1, &[]);
        assert!(decode(&[], &p, None).is_err());
        assert!(decode(&[0; 20], &p, None).is_err());
        let mut chunk = vec![0; 30];
        chunk[0] = 33;
        assert!(decode(&chunk, &p, None).is_err());
        // Whole elements are what another filter made of them, of any length.
        chunk[0] = 32;
        assert_eq!(decode(&chunk, &p, None).expect("whole"), [0; 9]);
        assert!(decode(&chunk, &p, Some(8)).is_err());
        chunk[0] = 16;
        assert!(decode(&chunk, &p, None).is_err());
        chunk[0] = 0;
        assert!(decode(&chunk, &p, Some(23)).is_err());
        assert!(decode(&chunk, &p, Some(24)).is_ok());
        assert!(decode(&chunk, &p[..7], None).is_err());
    }

    /// Padding with a fill value that is not a number does not keep the filter
    /// from working; older versions of libhdf5 cannot read what it would store.
    #[test]
    fn not_a_number_is_the_fill_value_when_that_is_one() {
        let values = [1.25f32, f32::NAN, 2.5, -3.0];
        let data: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut p = params(0, 2, 1, 4, 0, &[f32::NAN.to_bits()]);
        p[2] = 4;
        let (bits, back) = round_trip(&data, &p);
        assert!(bits < 32, "{bits}");
        assert_eq!(back, data);
        // Without one there is no code for it.
        let mut p = params(0, 2, 1, 4, 0, &[]);
        p[2] = 4;
        assert_eq!(round_trip(&data, &p), (32, data));
        // The smallest factor there is.
        assert!(encode(&[0; 16], &[0, 1 << 31, 4, 1, 4, 0, 0, 0]).is_ok());
    }
}
