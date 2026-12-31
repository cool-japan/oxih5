//! The n-bit filter (id 5): elements stored with only the bits their datatype
//! uses.
//!
//! The filter's parameters describe the datatype: an atomic type has a byte
//! order, a precision and a bit offset; arrays and compounds contain further
//! types; anything else is stored whole.

use crate::bitstream::{BitReader, BitWriter};
use crate::float_layout::FloatLayout;
use oxih5_core::{Dtype, OxiH5Error};

/// Types inside one another that are followed.
const MAX_DEPTH: usize = 32;

/// How the filter treats one datatype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Packing {
    Atomic {
        size: usize,
        big_endian: bool,
        precision: usize,
        offset: usize,
    },
    Array {
        size: usize,
        base: Box<Packing>,
    },
    Compound {
        size: usize,
        /// Byte offset and type of each member.
        members: Vec<(usize, Packing)>,
    },
    /// Stored as it is.
    Whole {
        size: usize,
    },
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("nbit: {what}"))
}

/// The filter's parameters, taken one by one.
pub(crate) struct Params<'a>(std::slice::Iter<'a, u32>);

impl<'a> Params<'a> {
    pub(crate) fn new(params: &'a [u32]) -> Self {
        Self(params.iter())
    }

    fn next(&mut self) -> Result<usize, OxiH5Error> {
        self.0
            .next()
            .map(|&v| v as usize)
            .ok_or_else(|| bad("parameters end early"))
    }

    pub(crate) fn packing(&mut self, depth: usize) -> Result<Packing, OxiH5Error> {
        if depth > MAX_DEPTH {
            return Err(bad("datatype nested too deeply"));
        }
        let (class, size) = (self.next()?, self.next()?);
        if size == 0 {
            return Err(bad("datatype of zero bytes"));
        }
        match class {
            1 => {
                let big_endian = self.next()? == 1;
                let (precision, offset) = (self.next()?, self.next()?);
                if precision == 0 || precision + offset > size * 8 {
                    return Err(bad(format!(
                        "{precision} bits at bit {offset} of {size} bytes"
                    )));
                }
                Ok(Packing::Atomic {
                    size,
                    big_endian,
                    precision,
                    offset,
                })
            }
            2 => {
                let base = Box::new(self.packing(depth + 1)?);
                if size % base.size() != 0 {
                    return Err(bad("array size is not a multiple of its elements"));
                }
                Ok(Packing::Array { size, base })
            }
            3 => {
                let count = self.next()?;
                let mut members = Vec::new();
                for _ in 0..count {
                    let offset = self.next()?;
                    let member = self.packing(depth + 1)?;
                    if offset + member.size() > size {
                        return Err(bad("member outside its compound"));
                    }
                    members.push((offset, member));
                }
                Ok(Packing::Compound { size, members })
            }
            4 => Ok(Packing::Whole { size }),
            other => Err(bad(format!("unknown datatype class {other}"))),
        }
    }
}

impl Packing {
    pub(crate) fn size(&self) -> usize {
        match self {
            Self::Atomic { size, .. }
            | Self::Array { size, .. }
            | Self::Compound { size, .. }
            | Self::Whole { size } => *size,
        }
    }

    /// Whether libhdf5 loses its place in the parameters: after an array of
    /// arrays or records, it goes on with those of the array's elements.
    fn misread_by_libhdf5(&self) -> bool {
        fn ends_astray(packing: &Packing) -> bool {
            match packing {
                Packing::Array { base, .. } => {
                    matches!(**base, Packing::Array { .. } | Packing::Compound { .. })
                }
                Packing::Compound { members, .. } => {
                    members.last().is_some_and(|(_, m)| ends_astray(m))
                }
                _ => false,
            }
        }
        match self {
            Self::Array { base, .. } => base.misread_by_libhdf5(),
            Self::Compound { members, .. } => {
                let before_last = members.len().saturating_sub(1);
                members[..before_last].iter().any(|(_, m)| ends_astray(m))
                    || members.iter().any(|(_, m)| m.misread_by_libhdf5())
            }
            _ => false,
        }
    }

    /// Whether an atomic type in it is wider than this filter can pack.
    fn too_wide(&self) -> bool {
        match self {
            Self::Atomic { size, .. } => *size > 16,
            Self::Array { base, .. } => base.too_wide(),
            Self::Compound { members, .. } => members.iter().any(|(_, m)| m.too_wide()),
            Self::Whole { .. } => false,
        }
    }

    /// Bits one element takes in the packed stream.
    fn bits(&self) -> usize {
        match self {
            Self::Atomic { precision, .. } => *precision,
            Self::Array { size, base } => (size / base.size()).saturating_mul(base.bits()),
            Self::Compound { members, .. } => members
                .iter()
                .fold(0, |acc, (_, m)| acc.saturating_add(m.bits())),
            Self::Whole { size } => size.saturating_mul(8),
        }
    }

    /// Unpack one element into `out`, which is zeroed.
    fn unpack(&self, bits: &mut BitReader<'_>, out: &mut [u8]) -> Option<()> {
        match self {
            Self::Atomic {
                size,
                big_endian,
                precision,
                offset,
            } => {
                let value = bits.read(*precision)? << offset;
                if *big_endian {
                    out.copy_from_slice(&value.to_be_bytes()[16 - size..]);
                } else {
                    out.copy_from_slice(&value.to_le_bytes()[..*size]);
                }
            }
            Self::Array { base, .. } => {
                for item in out.chunks_exact_mut(base.size()) {
                    base.unpack(bits, item)?;
                }
            }
            Self::Compound { members, .. } => {
                for (offset, member) in members {
                    member.unpack(bits, out.get_mut(*offset..offset + member.size())?)?;
                }
            }
            Self::Whole { .. } => {
                for byte in out {
                    *byte = bits.read(8)? as u8;
                }
            }
        }
        Some(())
    }

    /// Append the used bits of one element.
    fn pack(&self, element: &[u8], bits: &mut BitWriter) {
        match self {
            Self::Atomic {
                big_endian,
                precision,
                offset,
                ..
            } => {
                let fold = |acc: u128, &b: &u8| (acc << 8) | u128::from(b);
                let value = if *big_endian {
                    element.iter().fold(0, fold)
                } else {
                    element.iter().rev().fold(0, fold)
                };
                bits.write(value >> offset, *precision);
            }
            Self::Array { base, .. } => {
                for item in element.chunks_exact(base.size()) {
                    base.pack(item, bits);
                }
            }
            Self::Compound { members, .. } => {
                for (offset, member) in members {
                    member.pack(&element[*offset..offset + member.size()], bits);
                }
            }
            Self::Whole { .. } => {
                for &byte in element {
                    bits.write(byte.into(), 8);
                }
            }
        }
    }
}

/// Parameters that libhdf5 accepts at most.
const MAX_PARAMETERS: usize = 4096;

/// The filter's parameters for chunks of `count` elements of the type that
/// `datatype`, a datatype message, describes; as libhdf5 derives them.
///
/// For a type that uses all its bits, they tell the filter to do nothing.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the message is damaged, when the type needs more
/// parameters than libhdf5 accepts, or for floats in VAX byte order.
pub fn client_data(datatype: &[u8], count: usize) -> Result<Vec<u32>, OxiH5Error> {
    let count = u32::try_from(count).map_err(|_| bad(format!("{count} elements in a chunk")))?;
    let description = describe(datatype)?;
    if description.vax {
        return Err(bad("VAX byte order"));
    }
    let mut out = vec![0, u32::from(!description.partial), count];
    out.extend(description.params);
    if out[1] == 0 && Params::new(&out[3..]).packing(0)?.misread_by_libhdf5() {
        return Err(bad(
            "libhdf5 cannot read records with a member after an array of records or arrays",
        ));
    }
    // A type without numbers needs no description.
    if out.get(3) == Some(&4) {
        out.truncate(3);
    }
    if out.len() > MAX_PARAMETERS {
        return Err(bad(format!(
            "the datatype needs {} parameters, over the {MAX_PARAMETERS} that are possible",
            out.len()
        )));
    }
    out[0] = out.len() as u32;
    Ok(out)
}

/// What a datatype message says about the numbers in it.
#[derive(Default)]
pub(crate) struct Description {
    /// The filter's parameters for the type.
    pub(crate) params: Vec<u32>,
    /// Some numbers do not use all their bits.
    pub(crate) partial: bool,
    /// Some floats do not have the layout of IEEE 754 for their size.
    pub(crate) unusual: bool,
    /// Some floats have the byte order of the VAX.
    pub(crate) vax: bool,
    /// The layout of every integer (`None`) and float, in order. The inner
    /// value is `None` where the message makes no sense.
    pub(crate) floats: Vec<Option<Option<FloatLayout>>>,
    /// The base type of every enumeration and variable-length sequence, in
    /// order. The filter does not look into them.
    pub(crate) bases: Vec<Description>,
}

impl Description {
    /// Whether some numbers, in base types too, are not ordinary ones.
    pub(crate) fn is_special(&self) -> bool {
        self.partial || self.unusual || self.vax || self.bases.iter().any(Self::is_special)
    }
}

/// Describe the type in a datatype message.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the message is damaged.
pub(crate) fn describe(message: &[u8]) -> Result<Description, OxiH5Error> {
    let mut out = Description::default();
    describe_into(message, &mut out, 0)?;
    Ok(out)
}

/// Append one datatype. Returns the length of its message.
fn describe_into(message: &[u8], out: &mut Description, depth: usize) -> Result<usize, OxiH5Error> {
    let short = || bad("datatype message ends early");
    // Checks the whole message, so only positions remain to be found here.
    let (dtype, length) = crate::datatype::parse_datatype_consuming(message, depth)?;
    let head = message.get(..8).ok_or_else(short)?;
    let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    let version = head[0] >> 4;
    match dtype {
        Dtype::Int { .. } | Dtype::Float { .. } => {
            out.floats.push(match dtype {
                Dtype::Float { .. } => {
                    out.vax |= head[1] & 0x40 != 0;
                    let layout = FloatLayout::parse(message, size as usize);
                    let ordinary = FloatLayout::ieee(size as usize);
                    out.unusual |= ordinary.is_some() && layout != ordinary;
                    Some(layout)
                }
                _ => None,
            });
            let bits = message.get(8..12).ok_or_else(short)?;
            let offset = u32::from(u16::from_le_bytes([bits[0], bits[1]]));
            let precision = u32::from(u16::from_le_bytes([bits[2], bits[3]]));
            if offset != 0 || u64::from(precision) != u64::from(size) * 8 {
                out.partial = true;
            }
            out.params
                .extend([1, size, u32::from(head[1] & 1), precision, offset]);
        }
        Dtype::Array { dims, .. } => {
            out.params.extend([2, size]);
            // Dimensions; before version 3 also three unused bytes and a
            // permutation.
            let base = if version >= 3 {
                9 + 4 * dims.len()
            } else {
                12 + 8 * dims.len()
            };
            describe_into(message.get(base..).ok_or_else(short)?, out, depth + 1)?;
        }
        Dtype::Compound { fields, .. } => {
            out.params.extend([3, size, fields.len() as u32]);
            let offset_bytes = if version >= 3 {
                ((u32::BITS - size.leading_zeros()) as usize)
                    .div_ceil(8)
                    .max(1)
            } else {
                4
            };
            let mut at = 8;
            for field in fields {
                let rest = message.get(at..).ok_or_else(short)?;
                let name = rest.iter().position(|&b| b == 0).ok_or_else(short)? + 1;
                at += if version >= 3 {
                    name
                } else {
                    name.next_multiple_of(8)
                };
                at += offset_bytes;
                if version <= 1 {
                    if message.get(at).is_some_and(|&dims| dims != 0) {
                        return Err(bad("array member without array datatype"));
                    }
                    at += 28;
                }
                out.params.push(field.offset as u32);
                at += describe_into(message.get(at..).ok_or_else(short)?, out, depth + 1)?;
            }
        }
        Dtype::Enum { .. } | Dtype::VarLen { .. } => {
            out.params.extend([4, size]);
            let mut base = Description::default();
            describe_into(message.get(8..).ok_or_else(short)?, &mut base, depth + 1)?;
            out.bases.push(base);
        }
        _ => out.params.extend([4, size]),
    }
    Ok(length)
}

/// `None` when the parameters say that packing would save nothing, in which case
/// the data is stored unchanged. Otherwise the element count and type.
fn parse(params: &[u32]) -> Result<Option<(usize, Packing)>, OxiH5Error> {
    let mut p = Params(params.iter());
    let _count = p.next()?;
    // Nonzero: nothing to save.
    if p.next()? != 0 {
        return Ok(None);
    }
    let (count, packing) = (p.next()?, p.packing(0)?);
    if packing.too_wide() {
        return Err(OxiH5Error::NotImplemented(
            "nbit: numbers of more than 16 bytes".into(),
        ));
    }
    if packing.misread_by_libhdf5() {
        return Err(OxiH5Error::NotImplemented(
            "nbit: records with a member after an array of records or arrays, which libhdf5 \
             packs with the parameters of another member"
                .into(),
        ));
    }
    Ok(Some((count, packing)))
}

/// Undo the filter. `limit` is the size the result cannot exceed.
pub(crate) fn decode(
    data: &[u8],
    params: &[u32],
    limit: Option<usize>,
) -> Result<Vec<u8>, OxiH5Error> {
    let Some((count, packing)) = parse(params)? else {
        return Ok(data.to_vec());
    };
    // Every element has bits in the data, so the data bounds the result too.
    if packing.bits().saturating_mul(count) > data.len().saturating_mul(8) || packing.bits() == 0 {
        return Err(bad(format!(
            "{count} elements do not fit into {} bytes",
            data.len()
        )));
    }
    let len = crate::limits::byte_len(&[count as u64], packing.size())?;
    let mut out = crate::limits::alloc_filled(len, None, limit)?;
    let mut bits = BitReader::new(data);
    for element in out.chunks_exact_mut(packing.size()) {
        packing
            .unpack(&mut bits, element)
            .ok_or_else(|| bad("data ends early"))?;
    }
    Ok(out)
}

/// Apply the filter to a whole chunk.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when `data` is not the number of elements that the
/// parameters state.
pub fn encode(data: &[u8], params: &[u32]) -> Result<Vec<u8>, OxiH5Error> {
    let Some((count, packing)) = parse(params)? else {
        return Ok(data.to_vec());
    };
    if count.checked_mul(packing.size()) != Some(data.len()) {
        return Err(bad(format!("{} bytes for {count} elements", data.len())));
    }
    let mut bits = BitWriter::default();
    for element in data.chunks_exact(packing.size()) {
        packing.pack(element, &mut bits);
    }
    // libhdf5 always leaves one byte more than the bits need when they fill
    // whole bytes.
    let mut out = bits.finish();
    out.resize(packing.bits().saturating_mul(count) / 8 + 1, 0);
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A compound of an 11-bit integer at bit 3, big-endian, and two raw bytes.
    const RECORD: [u32; 17] = [17, 0, 3, 3, 5, 2, 0, 1, 2, 1, 11, 3, 3, 4, 2, 0, 0];

    #[test]
    fn a_compound_round_trips_without_its_unused_bits() {
        let params = &RECORD[..15];
        let data: Vec<u8> = (0..3u16)
            .flat_map(|i| {
                let [a, b] = ((0x7FF - i) << 3).to_be_bytes();
                [a, b, 0, i as u8, 0xEE]
            })
            .collect();
        let packed = encode(&data, params).expect("encode");
        assert_eq!(packed.len(), 3 * 27 / 8 + 1);
        assert_eq!(decode(&packed, params, Some(15)).expect("decode"), data);
        assert!(decode(&packed, params, Some(14)).is_err());
        assert!(decode(&packed[..5], params, None).is_err());
    }

    /// A 16-bit integer whose numbers have 11 bits from bit 3 on.
    pub(crate) fn eleven_bits(big_endian: bool) -> Vec<u8> {
        vec![
            0x10,
            8 | u8::from(big_endian),
            0,
            0,
            2,
            0,
            0,
            0,
            3,
            0,
            11,
            0,
        ]
    }

    /// Parameters and chunks as libhdf5 2.0.0 writes them for -5 to 4.
    #[test]
    fn chunks_have_the_bytes_of_libhdf5() {
        #[rustfmt::skip]
        let chunk = [0xff, 0x7f, 0xf3, 0xfe, 0xff, 0xef, 0xfe, 0, 0, 0x08, 0x02, 0, 0x60, 0x10];
        for big_endian in [false, true] {
            let data: Vec<u8> = (-5i16..5)
                .flat_map(|v| {
                    let v = (v & 0x7FF) << 3;
                    if big_endian {
                        v.to_be_bytes()
                    } else {
                        v.to_le_bytes()
                    }
                })
                .collect();
            let params = client_data(&eleven_bits(big_endian), 10).expect("parameters");
            assert_eq!(params, [8, 0, 10, 1, 2, big_endian.into(), 11, 3]);
            assert_eq!(encode(&data, &params).expect("encode"), chunk);
            assert_eq!(decode(&chunk, &params, Some(20)).expect("decode"), data);
        }
    }

    #[test]
    fn a_datatype_message_gives_the_parameters() {
        // Nothing to gain: a string, then an integer with all its bits.
        let string = [0x13, 0, 0, 0, 5, 0, 0, 0];
        assert_eq!(client_data(&string, 2).expect("string"), [3, 1, 2]);
        let whole = [0x10, 8, 0, 0, 2, 0, 0, 0, 0, 0, 16, 0];
        let params = client_data(&whole, 10).expect("integer");
        assert_eq!(params, [8, 1, 10, 1, 2, 0, 16, 0]);
        assert_eq!(encode(&[7; 20], &params).expect("unchanged"), [7; 20]);

        // An array of three.
        let mut array = vec![
            0x2A, 0, 0, 0, 6, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
        ];
        array.extend(eleven_bits(false));
        let want = [10, 0, 2, 2, 6, 1, 2, 0, 11, 3];
        assert_eq!(client_data(&array, 2).expect("array"), want);
        array.truncate(24);
        assert!(client_data(&array, 2).is_err());
    }

    /// A version-3 record of one-letter members.
    pub(crate) fn record(size: u8, members: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = vec![0x36, members.len() as u8, 0, 0, size, 0, 0, 0];
        for (offset, member) in members {
            out.extend([b'm', 0, *offset]);
            out.extend_from_slice(member);
        }
        out
    }

    #[test]
    fn records_that_libhdf5_would_misread_are_refused() {
        let small = eleven_bits(false);
        let inner = record(4, &[(1, &small)]);
        let want = [16, 0, 1, 3, 9, 2, 0, 3, 4, 1, 1, 1, 2, 0, 11, 3];
        let nested = record(9, &[(0, &inner), (5, &small)]);
        let params = client_data(&nested, 1).expect("records in records");
        assert_eq!(params[..16][1..], want[1..]);

        let mut array = vec![0x3A, 0, 0, 0, 8, 0, 0, 0, 1, 2, 0, 0, 0];
        array.extend(&inner);
        assert!(client_data(&array, 1).is_ok());
        assert!(client_data(&record(12, &[(0, &small), (2, &array)]), 1).is_ok());
        let tail = record(12, &[(0, &array)]);
        for members in [[(0, &array[..]), (8, &small)], [(0, &tail), (12, &small)]] {
            assert!(client_data(&record(20, &members), 1).is_err());
        }
    }

    #[test]
    fn damaged_parameters_are_errors() {
        for params in [
            &[][..],
            &[8, 0, 4, 1, 4, 0, 33, 0],
            &[8, 0, 4, 1, 0, 0, 8, 0],
            &[8, 0, 4, 9, 4],
            &[8, 0, 4, 3, 4, 1, 2, 4, 4],
            &[8, 0, 4, 2, 5, 4, 2],
        ] {
            assert!(decode(&[0; 64], params, None).is_err(), "{params:?}");
        }
    }

    /// libhdf5 reads the wrong parameters for such records and packs them with
    /// those, so neither side of this filter may take them at their word.
    #[test]
    fn records_packed_with_wrong_parameters_are_refused() {
        // A record of an array of arrays of an 11-bit integer, and one more.
        let integer = [1, 2, 0, 11, 0];
        let mut params = vec![0, 0, 1, 3, 10, 2, 0, 2, 8, 2, 4];
        params.extend(integer);
        params.push(8);
        params.extend(integer);
        for result in [decode(&[0; 20], &params, None), encode(&[0; 10], &params)] {
            assert!(
                matches!(result, Err(OxiH5Error::NotImplemented(_))),
                "{result:?}"
            );
        }
    }
}
