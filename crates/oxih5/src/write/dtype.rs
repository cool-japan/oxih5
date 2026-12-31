//! Datatype message bodies for every class the reader can represent.
//!
//! [`super::elem::ElemType`] is a closed, `Copy` set of types whose datatype
//! message has a fixed size.  Every other type — compound, variable-length,
//! array, enumeration, opaque, bitfield, reference, integers of odd widths, and
//! any nesting of these — is encoded here, once, when the dataset or attribute
//! is declared: [`encode_dtype`] turns an [`oxih5_core::Dtype`] into an
//! [`EncodedDtype`], whose bytes the object header then copies.
//!
//! # Versions
//!
//! A datatype message carries a version in *each* nested type.  The array class
//! came with version 2 and has no older form; everything else is written as
//! version 1, which every libhdf5 reads.  libhdf5 does not mix the two freely,
//! and this module follows it:
//!
//! * an array is version 2, its base type stays as it is;
//! * a sequence has the version of its base type;
//! * a compound has the highest version of its members, and its compound, enum,
//!   sequence and array members, at any depth, are raised to that version.
//!
//! Atomic types stay at version 1.  Version 1 of a compound describes each
//! member with a block of obsolete array dimensions ([`MEMBER_DIM_BLOCK`]),
//! which version 2 leaves out.
//!
//! Nested types are written in their natural, unpadded length: a reader
//! advances by the length a type consumes, not on an 8-byte grid.

use std::collections::HashSet;

use oxih5_core::{ByteOrder, Charset, CompoundField, Dtype, OxiH5Error, RefType};

use super::elem::{dtype_to_elem_type, write_nested_datatype_body, VLEN_REF_SIZE};
use super::{narrow, pad8};

/// Bytes of obsolete per-member array description in a version-1 compound:
/// dimensionality (1), reserved (3), permutation (4), reserved (4), and four
/// 4-byte dimension sizes.  Always zero, always present.
const MEMBER_DIM_BLOCK: usize = 28;

/// Fixed prefix of every datatype message body: class/version, three bit-field
/// bytes, and the element size.
#[cfg(test)]
const DT_PREFIX: usize = 8;

/// Largest number of members a 24-bit count can express.
const MAX_MEMBERS: usize = (1 << 24) - 1;

/// Datatype message version the array class was introduced with.
const ARRAY_DT_VERSION: u8 = 2;

/// Most dimensions an array datatype may have, as in libhdf5 (`H5S_MAX_RANK`).
const MAX_ARRAY_DIMS: usize = 32;

/// Deepest nesting written, counting the outermost type as 0 and the integer
/// inside an enumeration as a level of its own.
///
/// The value decoder in `oxih5_format::values` goes this deep and no deeper.
const MAX_DTYPE_DEPTH: usize = 15;

/// Largest datatype message body: an object header message has a 16-bit size,
/// which counts the padding to a multiple of 8.
const MAX_DTYPE_BODY: usize = u16::MAX as usize & !7;

/// A datatype message body together with what the writer needs to know about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodedDtype {
    /// The datatype message body, ready to copy into an object header.
    pub(crate) body: Vec<u8>,
    /// On-disk size of one element, in bytes — the dataset's stride.
    pub(crate) elem_size: usize,
    /// What the type is, for diagnostics only.
    pub(crate) label: String,
    /// For a class-9 sequence, the on-disk size of one element of its base.
    pub(crate) vlen_width: Option<usize>,
    /// Elements hold file addresses (references, or global-heap IDs of
    /// variable-length values), which are known only once the file is laid out.
    pub(crate) needs_patches: bool,
}

/// Shorthand for the one error kind this module raises.
fn bad(message: impl Into<String>) -> OxiH5Error {
    OxiH5Error::Format(message.into())
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Encode any datatype.
///
/// # Errors
///
/// Returns `OxiH5Error::Format`, naming the member it is in, for a type that
/// HDF5 or the reader has no form of: a width outside the class's range, a
/// compound without members or with overlapping ones, an empty or duplicate
/// name, an enumeration over something other than an integer, an array without
/// dimensions, nesting deeper than [`MAX_DTYPE_DEPTH`], or a message body over
/// 64 KiB.
pub(crate) fn encode_dtype(dtype: &Dtype) -> Result<EncodedDtype, OxiH5Error> {
    check_depth(dtype, 0)?;
    let mut body = Vec::new();
    let elem_size = encode_type(dtype, None, &mut body)?;
    if body.len() > MAX_DTYPE_BODY {
        return Err(bad(format!(
            "the datatype takes {} bytes to describe, over the {MAX_DTYPE_BODY} an object \
             header message can hold",
            body.len()
        )));
    }
    Ok(EncodedDtype {
        body,
        elem_size,
        label: dtype.to_string(),
        vlen_width: match dtype {
            Dtype::VarLen { base } => base.stored_size(),
            _ => None,
        },
        needs_patches: patched_part(dtype).is_some(),
    })
}

/// Encode a datatype for an entry point that takes raw element bytes.
///
/// # Errors
///
/// As [`encode_dtype`], and for a type whose elements hold file addresses: the
/// caller cannot know those, so the bytes could not be right.
pub(crate) fn encode_raw_dtype(dtype: &Dtype) -> Result<EncodedDtype, OxiH5Error> {
    let encoded = encode_dtype(dtype)?;
    match patched_part(dtype) {
        Some(part) => Err(bad(format!(
            "{part}: its elements are references or global heap references, whose addresses \
             are known only once the file is laid out; use create_dataset_from_values"
        ))),
        None => Ok(encoded),
    }
}

/// Encode a compound datatype for raw record bytes.
///
/// # Errors
///
/// As [`encode_raw_dtype`].
pub(crate) fn compound(
    fields: &[CompoundField],
    struct_size: usize,
) -> Result<EncodedDtype, OxiH5Error> {
    encode_raw_dtype(&Dtype::Compound {
        fields: fields.to_vec(),
        size: struct_size,
    })
}

/// Encode a sequence datatype whose elements are raw bytes of `base`.
///
/// The sequences themselves are global heap objects, which the writer lays out;
/// only `base` must not need any address.
///
/// # Errors
///
/// As [`encode_raw_dtype`].
pub(crate) fn vlen_sequence(base: &Dtype) -> Result<EncodedDtype, OxiH5Error> {
    encode_raw_dtype(base)?;
    encode_dtype(&Dtype::VarLen {
        base: Box::new(base.clone()),
    })
}

/// Encode an array datatype for raw element bytes.
///
/// # Errors
///
/// As [`encode_raw_dtype`].
pub(crate) fn array(base: &Dtype, dims: &[usize]) -> Result<EncodedDtype, OxiH5Error> {
    encode_raw_dtype(&Dtype::Array {
        base: Box::new(base.clone()),
        dims: dims.to_vec(),
    })
}

/// Encode an opaque datatype: `size` uninterpreted bytes carrying `tag`.
///
/// # Errors
///
/// As [`encode_dtype`].
pub(crate) fn opaque(size: usize, tag: &str) -> Result<EncodedDtype, OxiH5Error> {
    encode_dtype(&Dtype::Opaque {
        size,
        tag: tag.to_string(),
    })
}

/// Encode a bitfield datatype of `size` bytes.
///
/// # Errors
///
/// As [`encode_dtype`].
pub(crate) fn bitfield(size: usize, order: ByteOrder) -> Result<EncodedDtype, OxiH5Error> {
    encode_dtype(&Dtype::Bitfield { size, order })
}

// ---------------------------------------------------------------------------
// Questions about a type
// ---------------------------------------------------------------------------

/// The types directly inside `dtype`.
fn children(dtype: &Dtype) -> Vec<&Dtype> {
    match dtype {
        Dtype::Compound { fields, .. } => fields.iter().map(|f| &f.dtype).collect(),
        Dtype::Array { base, .. } | Dtype::Enum { base, .. } | Dtype::VarLen { base } => {
            vec![base]
        }
        _ => Vec::new(),
    }
}

/// Refuse a type that is nested too deeply, before anything else recurses.
fn check_depth(dtype: &Dtype, depth: usize) -> Result<(), OxiH5Error> {
    if depth > MAX_DTYPE_DEPTH {
        return Err(bad(format!(
            "the datatype is nested more than {MAX_DTYPE_DEPTH} levels deep"
        )));
    }
    children(dtype)
        .into_iter()
        .try_for_each(|child| check_depth(child, depth + 1))
}

/// Where a type holds references or variable-length values, if it does.
fn patched_part(dtype: &Dtype) -> Option<String> {
    match dtype {
        Dtype::VarLen { .. } => Some("a variable-length sequence".to_string()),
        Dtype::String {
            fixed_len: None, ..
        } => Some("a variable-length string".to_string()),
        Dtype::Reference { ref_type } => Some(format!("{ref_type:?} references").to_lowercase()),
        Dtype::Array { base, .. } => patched_part(base).map(|part| format!("array of {part}")),
        Dtype::Compound { fields, .. } => fields.iter().find_map(|field| {
            patched_part(&field.dtype)
                .map(|part| format!("compound member '{}': {part}", field.name))
        }),
        _ => None,
    }
}

/// The version a type gets when nothing around it asks for a higher one.
fn own_version(dtype: &Dtype) -> u8 {
    let inner = children(dtype).into_iter().map(own_version).max();
    match dtype {
        Dtype::Array { .. } => ARRAY_DT_VERSION,
        _ => inner.unwrap_or(1),
    }
}

// ---------------------------------------------------------------------------
// The encoder
// ---------------------------------------------------------------------------

/// Append the 8-byte prefix every datatype body starts with.
fn push_prefix(
    out: &mut Vec<u8>,
    class: u8,
    version: u8,
    bits: [u8; 3],
    size: usize,
) -> Result<(), OxiH5Error> {
    let size: u32 =
        u32::try_from(size).map_err(|_| bad(format!("an element of {size} bytes is too large")))?;
    out.push((version << 4) | class);
    out.extend_from_slice(&bits);
    out.extend_from_slice(&size.to_le_bytes());
    Ok(())
}

/// The class bit field that counts the members of a compound or enumeration.
fn member_count_bits(what: &str, count: usize) -> Result<[u8; 3], OxiH5Error> {
    if count == 0 {
        return Err(bad(format!("{what} must have at least one member")));
    }
    if count > MAX_MEMBERS {
        return Err(bad(format!(
            "{what} has {count} members, over the {MAX_MEMBERS} its message can count"
        )));
    }
    let [a, b, c, ..] = count.to_le_bytes();
    Ok([a, b, c])
}

/// Check a compound's or enumeration's member name against the ones before it.
fn check_member_name<'a>(
    what: &str,
    name: &'a str,
    seen: &mut HashSet<&'a str>,
) -> Result<(), OxiH5Error> {
    if name.is_empty() {
        return Err(bad(format!("{what} member name must not be empty")));
    }
    if name.contains('\0') {
        return Err(bad(format!(
            "{what} member name '{}' contains a NUL byte, at which a reader would cut it off",
            name.escape_debug()
        )));
    }
    if !seen.insert(name) {
        return Err(bad(format!(
            "{what} datatype has two members named '{name}'"
        )));
    }
    Ok(())
}

/// Append a NUL-terminated name, padded to 8 bytes as versions 1 and 2 have it.
fn push_name(out: &mut Vec<u8>, name: &str) {
    let end = out.len() + pad8(name.len() + 1);
    out.extend_from_slice(name.as_bytes());
    out.resize(end, 0);
}

/// Bit 0 of the class bit field of a type with a byte order.
const fn order_bit(order: ByteOrder) -> u8 {
    match order {
        ByteOrder::Little => 0,
        ByteOrder::Big => 1,
    }
}

/// Append `dtype` to `out`; returns the on-disk size of one element.
///
/// `version` is what an enclosing compound demands of the types in it.
fn encode_type(dtype: &Dtype, version: Option<u8>, out: &mut Vec<u8>) -> Result<usize, OxiH5Error> {
    let own = || version.unwrap_or_else(|| own_version(dtype));
    match dtype {
        Dtype::Int {
            size,
            signed,
            order,
        } => {
            check_width("an integer", *size)?;
            let bits = order_bit(*order) | (u8::from(*signed) << 3);
            push_prefix(out, 0, 1, [bits, 0, 0], *size)?;
            push_precision(out, *size)
        }

        Dtype::Float { size, .. } => {
            let elem = dtype_to_elem_type(dtype).map_err(|_| {
                bad(format!(
                    "a floating-point number must be 2, 4 or 8 bytes wide, not {size}"
                ))
            })?;
            let start = out.len();
            out.resize(start + elem.nested_dt_body_size(), 0);
            write_nested_datatype_body(out, start, elem)?;
            Ok(*size)
        }

        Dtype::String {
            fixed_len: Some(len),
            charset,
        } => {
            if *len == 0 {
                return Err(bad(
                    "a fixed-length string must be at least one byte wide".to_string()
                ));
            }
            // Bits 0–3: padded with NULs.  Bits 4–7: character set.
            let bits = 0x01 | (charset_code(charset) << 4);
            push_prefix(out, 3, 1, [bits, 0, 0], *len)?;
            Ok(*len)
        }

        Dtype::String {
            fixed_len: None,
            charset,
        } => {
            // As libhdf5 writes it: terminated by NUL, over unsigned bytes.
            let bits = [0x01, charset_code(charset), 0];
            push_prefix(out, 9, own(), bits, VLEN_REF_SIZE)?;
            push_prefix(out, 0, 1, [0; 3], 1)?;
            push_precision(out, 1)?;
            Ok(VLEN_REF_SIZE)
        }

        Dtype::Bitfield { size, order } => {
            check_width("a bitfield", *size)?;
            push_prefix(out, 4, 1, [order_bit(*order), 0, 0], *size)?;
            push_precision(out, *size)
        }

        Dtype::Opaque { size, tag } => {
            if *size == 0 {
                return Err(bad("an opaque datatype must be at least one byte wide"));
            }
            if tag.contains('\0') {
                return Err(bad("an opaque datatype tag must not contain a NUL byte"));
            }
            // The tag's padded length, terminator included, is in bits 0–7.
            let span = u8::try_from(pad8(tag.len() + 1)).map_err(|_| {
                bad(format!(
                    "an opaque datatype tag of {} bytes is over the 247 the format can hold",
                    tag.len()
                ))
            })?;
            push_prefix(out, 5, 1, [span, 0, 0], *size)?;
            push_name(out, tag);
            Ok(*size)
        }

        Dtype::Reference { ref_type } => {
            let (kind, size) = match ref_type {
                RefType::Object => (0, 8),
                RefType::Region => (1, 12),
            };
            push_prefix(out, 7, 1, [kind, 0, 0], size)?;
            Ok(size)
        }

        Dtype::VarLen { base } => {
            push_prefix(out, 9, own(), [0; 3], VLEN_REF_SIZE)?;
            encode_type(base, version, out)
                .map_err(|e| within("variable-length sequence base", e))?;
            Ok(VLEN_REF_SIZE)
        }

        Dtype::Array { base, dims } => encode_array(base, dims, own(), version, out),
        Dtype::Enum { base, members } => encode_enum(base, members, own(), out),
        Dtype::Compound { fields, size } => encode_compound(fields, *size, own(), out),
    }
}

/// Class bits of a character set.
const fn charset_code(charset: &Charset) -> u8 {
    match charset {
        Charset::Ascii => 0,
        Charset::Utf8 => 1,
    }
}

/// The widths an integer or bitfield can have: what fits the reader's 64 bits.
fn check_width(what: &str, size: usize) -> Result<(), OxiH5Error> {
    if (1..=8).contains(&size) {
        Ok(())
    } else {
        Err(bad(format!("{what} must be 1 to 8 bytes wide, not {size}")))
    }
}

/// Append bit offset 0 and full precision; returns `size`.
fn push_precision(out: &mut Vec<u8>, size: usize) -> Result<usize, OxiH5Error> {
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&narrow::<u16>("bit precision", size * 8)?.to_le_bytes());
    Ok(size)
}

/// Say which part of a type an error is about.
fn within(part: &str, error: OxiH5Error) -> OxiH5Error {
    match error {
        OxiH5Error::Format(message) => bad(format!("{part}: {message}")),
        other => other,
    }
}

/// Append an array type: dimensionality, reserved bytes, sizes, permutation.
fn encode_array(
    base: &Dtype,
    dims: &[usize],
    own: u8,
    version: Option<u8>,
    out: &mut Vec<u8>,
) -> Result<usize, OxiH5Error> {
    if dims.is_empty() {
        return Err(bad("an array datatype must have at least one dimension"));
    }
    if dims.len() > MAX_ARRAY_DIMS {
        return Err(bad(format!(
            "an array datatype has {} dimensions, over the limit of {MAX_ARRAY_DIMS}",
            dims.len()
        )));
    }
    let start = out.len();
    push_prefix(out, 10, own, [0; 3], 0)?;
    out.extend_from_slice(&[narrow("array dimensionality", dims.len())?, 0, 0, 0]);
    let mut count = 1usize;
    for &dim in dims {
        if dim == 0 {
            return Err(bad("an array datatype dimension must not be zero"));
        }
        count = count
            .checked_mul(dim)
            .ok_or_else(|| bad("the extent of an array datatype overflows"))?;
        let dim =
            u32::try_from(dim).map_err(|_| bad(format!("array dimension {dim} is too large")))?;
        out.extend_from_slice(&dim.to_le_bytes());
    }
    // The permutation is always the identity, and readers ignore it.
    for (index, _) in (0u32..).zip(dims) {
        out.extend_from_slice(&index.to_le_bytes());
    }
    let base_size = encode_type(base, version, out).map_err(|e| within("array base", e))?;
    let size = count
        .checked_mul(base_size)
        .ok_or_else(|| bad("the byte size of an array datatype overflows"))?;
    let field = u32::try_from(size)
        .map_err(|_| bad(format!("an array datatype of {size} bytes is too large")))?;
    out[start + 4..start + 8].copy_from_slice(&field.to_le_bytes());
    Ok(size)
}

/// The bytes of an enumeration member or value, encoded as the base integer.
///
/// `None` when the value does not fit.  A 64-bit unsigned base takes the bit
/// pattern of a negative value, which is how the reader reports the numbers
/// above `i64::MAX`.
pub(crate) fn enum_value_bytes(base: &Dtype, value: i64) -> Option<Vec<u8>> {
    let Dtype::Int {
        size,
        signed,
        order,
    } = base
    else {
        return None;
    };
    let fits = match (signed, size) {
        (_, 8) => true,
        (_, 0 | 9..) => false,
        (true, _) => {
            let limit = 1i64 << (size * 8 - 1);
            (-limit..limit).contains(&value)
        }
        (false, _) => (0..1i64 << (size * 8)).contains(&value),
    };
    fits.then(|| int_bytes(value as u64, *size, *order))
}

/// The low `size` (1–8) bytes of `value` in a byte order.
pub(crate) fn int_bytes(value: u64, size: usize, order: ByteOrder) -> Vec<u8> {
    let mut bytes = value.to_le_bytes()[..size.min(8)].to_vec();
    if order == ByteOrder::Big {
        bytes.reverse();
    }
    bytes
}

/// Append an enumeration: the base integer, all names, then all values.
fn encode_enum(
    base: &Dtype,
    members: &[(String, i64)],
    own: u8,
    out: &mut Vec<u8>,
) -> Result<usize, OxiH5Error> {
    let Dtype::Int { size, .. } = base else {
        return Err(bad(format!(
            "an enumeration must be over an integer type, not {base}"
        )));
    };
    let bits = member_count_bits("an enumeration", members.len())?;
    push_prefix(out, 8, own, bits, *size)?;
    encode_type(base, None, out).map_err(|e| within("enumeration base", e))?;

    let mut names = HashSet::new();
    let mut numbers = HashSet::new();
    for (name, value) in members {
        check_member_name("an enumeration", name, &mut names)?;
        if !numbers.insert(value) {
            return Err(bad(format!(
                "enumeration member '{name}' has the value {value}, like one before it"
            )));
        }
        push_name(out, name);
    }
    for (name, value) in members {
        let bytes = enum_value_bytes(base, *value).ok_or_else(|| {
            bad(format!(
                "enumeration member '{name}': {value} does not fit {base}"
            ))
        })?;
        out.extend_from_slice(&bytes);
    }
    Ok(*size)
}

/// Append a compound: each member's name, offset and type.
///
/// Members keep the order and the offsets they were declared with, so that a
/// padded record and a packed one stay two different types.
fn encode_compound(
    fields: &[CompoundField],
    size: usize,
    own: u8,
    out: &mut Vec<u8>,
) -> Result<usize, OxiH5Error> {
    let bits = member_count_bits("a compound datatype", fields.len())?;
    if size == 0 {
        return Err(bad("a compound datatype must have a non-zero struct size"));
    }
    push_prefix(out, 6, own, bits, size)?;

    let mut names = HashSet::new();
    let mut extents = Vec::with_capacity(fields.len());
    for field in fields {
        check_member_name("a compound", &field.name, &mut names)?;
        push_name(out, &field.name);
        let offset = u32::try_from(field.offset).map_err(|_| {
            bad(format!(
                "compound member '{}': offset {} is too large",
                field.name, field.offset
            ))
        })?;
        out.extend_from_slice(&offset.to_le_bytes());
        if own == 1 {
            out.resize(out.len() + MEMBER_DIM_BLOCK, 0);
        }
        let width = encode_type(&field.dtype, Some(own), out)
            .map_err(|e| within(&format!("compound member '{}'", field.name), e))?;
        let end = field.offset.saturating_add(width);
        if end > size {
            return Err(bad(format!(
                "compound member '{}' occupies bytes {}..{end} of a {size}-byte record",
                field.name, field.offset
            )));
        }
        extents.push((field.offset, end, field.name.as_str()));
        if out.len() > MAX_DTYPE_BODY {
            return Err(bad(format!(
                "the datatype takes more than the {MAX_DTYPE_BODY} bytes an object header \
                 message can hold, at compound member '{}'",
                field.name
            )));
        }
    }

    extents.sort_unstable();
    for pair in extents.windows(2) {
        if let [(_, end, _), (start, _, name)] = pair {
            if start < end {
                return Err(bad(format!(
                    "compound member '{name}' at offset {start} overlaps another member"
                )));
            }
        }
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write::elem::ElemType;
    use oxih5_core::Charset;
    use oxih5_format::datatype::parse_datatype;

    fn field(name: &str, offset: usize, dtype: Dtype) -> CompoundField {
        CompoundField {
            name: name.to_string(),
            offset,
            dtype,
        }
    }

    fn i32_dtype() -> Dtype {
        Dtype::Int {
            size: 4,
            signed: true,
            order: ByteOrder::Little,
        }
    }

    fn f64_dtype() -> Dtype {
        Dtype::Float {
            size: 8,
            order: ByteOrder::Little,
        }
    }

    /// Byte-pinned against the compound datatype message h5py 3.16 / libhdf5
    /// 2.0.0 wrote for `numpy.dtype([('a', '<i4'), ('b', '<f8')])`.
    #[test]
    fn compound_body_matches_libhdf5_byte_for_byte() {
        let encoded = compound(
            &[field("a", 0, i32_dtype()), field("b", 4, f64_dtype())],
            12,
        )
        .expect("encode");

        let mut want: Vec<u8> = vec![0x16, 0x02, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00];
        // Member "a": name padded to 8, offset 0, 28 zero bytes, i32 base.
        want.extend_from_slice(b"a\0\0\0\0\0\0\0");
        want.extend_from_slice(&0u32.to_le_bytes());
        want.extend_from_slice(&[0u8; MEMBER_DIM_BLOCK]);
        want.extend_from_slice(&[
            0x10, 0x08, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0, 0, 0x20, 0x00,
        ]);
        // Member "b": name padded to 8, offset 4, 28 zero bytes, f64 base.
        want.extend_from_slice(b"b\0\0\0\0\0\0\0");
        want.extend_from_slice(&4u32.to_le_bytes());
        want.extend_from_slice(&[0u8; MEMBER_DIM_BLOCK]);
        want.extend_from_slice(&[
            0x11, 0x20, 0x3f, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x34, 0x0b,
            0x00, 0x34, 0xff, 0x03, 0x00, 0x00,
        ]);
        assert_eq!(encoded.body, want);
        assert_eq!(encoded.elem_size, 12);
    }

    /// Anything this module writes must decode back through the reader that
    /// parses datatype messages, with the same members, offsets and types.
    #[test]
    fn compound_round_trips_through_the_reader() {
        let encoded = compound(
            &[
                field("id", 0, i32_dtype()),
                field("value", 4, f64_dtype()),
                field(
                    "label",
                    12,
                    Dtype::String {
                        fixed_len: Some(8),
                        charset: Charset::Ascii,
                    },
                ),
            ],
            20,
        )
        .expect("encode");

        let dtype = parse_datatype(&encoded.body).expect("parse");
        let Dtype::Compound { fields, .. } = &dtype else {
            panic!("expected a compound, got {dtype:?}");
        };
        assert_eq!(fields.len(), 3);
        assert_eq!(fields[0].name, "id");
        assert_eq!(fields[0].offset, 0);
        assert_eq!(fields[0].dtype, i32_dtype());
        assert_eq!(fields[1].name, "value");
        assert_eq!(fields[1].offset, 4);
        assert_eq!(fields[1].dtype, f64_dtype());
        assert_eq!(fields[2].name, "label");
        assert_eq!(fields[2].offset, 12);
        assert!(matches!(
            fields[2].dtype,
            Dtype::String {
                fixed_len: Some(8),
                ..
            }
        ));
        assert_eq!(dtype.size(), Some(20));
    }

    /// A record laid out with padding declares the offsets that padding
    /// produces; the encoder must not silently re-pack them.
    #[test]
    fn compound_honours_declared_offsets_including_padding() {
        let encoded = compound(
            &[field("a", 0, i32_dtype()), field("b", 8, f64_dtype())],
            16,
        )
        .expect("encode");
        let Dtype::Compound { fields, .. } = parse_datatype(&encoded.body).expect("parse") else {
            panic!("expected a compound");
        };
        assert_eq!(fields[1].offset, 8, "the 4-byte hole is preserved");
    }

    #[test]
    fn compound_rejects_malformed_member_lists() {
        let overlap = compound(
            &[field("a", 0, f64_dtype()), field("b", 4, i32_dtype())],
            12,
        )
        .expect_err("overlap");
        assert!(format!("{overlap}").contains("overlaps"), "{overlap}");

        let over = compound(&[field("a", 8, f64_dtype())], 12).expect_err("past the end");
        assert!(format!("{over}").contains("8..16"), "{over}");

        let dup = compound(&[field("a", 0, i32_dtype()), field("a", 4, i32_dtype())], 8)
            .expect_err("duplicate");
        assert!(format!("{dup}").contains("two members named"), "{dup}");

        let empty_name = compound(&[field("", 0, i32_dtype())], 4).expect_err("empty member name");
        assert!(format!("{empty_name}").contains("must not be empty"));

        assert!(compound(&[], 4).is_err(), "no members");
        assert!(
            compound(&[field("a", 0, i32_dtype())], 0).is_err(),
            "no size"
        );

        let bad_type = compound(
            &[field(
                "a",
                0,
                Dtype::Reference {
                    ref_type: oxih5_core::RefType::Object,
                },
            )],
            8,
        )
        .expect_err("unwritable member type");
        assert!(
            format!("{bad_type}").contains("compound member 'a'"),
            "{bad_type}"
        );
    }

    /// Byte-pinned against libhdf5's `h5py.vlen_dtype(numpy.int32)`.
    #[test]
    fn vlen_sequence_body_matches_libhdf5() {
        let encoded = vlen_sequence(&i32_dtype()).expect("encode");
        assert_eq!(
            encoded.body,
            vec![
                0x19, 0x00, 0x00, 0x00, // class 9 v1, sequence
                0x10, 0x00, 0x00, 0x00, // 16-byte on-disk reference
                0x10, 0x08, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20,
                0x00, // i32 base
            ]
        );
        assert_eq!(encoded.elem_size, 16);
        assert_eq!(encoded.vlen_width, Some(4));

        let dtype = parse_datatype(&encoded.body).expect("parse");
        assert_eq!(
            dtype,
            Dtype::VarLen {
                base: Box::new(i32_dtype())
            }
        );
    }

    #[test]
    fn vlen_sequence_covers_every_fixed_base_and_refuses_vlen_ones() {
        let int = |size| Dtype::Int {
            size,
            signed: false,
            order: ByteOrder::Big,
        };
        let pair = Dtype::Compound {
            fields: vec![field("a", 0, i32_dtype()), field("b", 4, f64_dtype())],
            size: 16,
        };
        for base in [f64_dtype(), int(1), int(2), int(3), pair] {
            let encoded = vlen_sequence(&base).expect("encode");
            assert_eq!(encoded.vlen_width, base.size());
            let parsed = parse_datatype(&encoded.body).expect("parse");
            assert_eq!(
                parsed,
                Dtype::VarLen {
                    base: Box::new(base)
                }
            );
        }
        let err = vlen_sequence(&vlen_str(Charset::Utf8)).expect_err("nested vlen");
        assert!(format!("{err}").contains("heap references"), "{err}");
        assert!(format!("{err}").contains("create_dataset_from_values"));
    }

    /// Byte-pinned against `h5t.array_create(h5t.NATIVE_INT32, (2, 3))` as
    /// **h5py 3.16 / libhdf5 2.0.0** encodes it — including the version-2
    /// class byte, without which libhdf5 refuses the file outright.
    #[test]
    fn array_body_matches_libhdf5_byte_for_byte() {
        let encoded = array(&i32_dtype(), &[2, 3]).expect("encode");
        assert_eq!(
            encoded.body,
            vec![
                0x2a, 0x00, 0x00, 0x00, // class 10 (array), version 2
                0x18, 0x00, 0x00, 0x00, // element size = 24
                0x02, 0x00, 0x00, 0x00, // dimensionality = 2, then 3 reserved
                0x02, 0x00, 0x00, 0x00, // dim[0]
                0x03, 0x00, 0x00, 0x00, // dim[1]
                0x00, 0x00, 0x00, 0x00, // permutation[0]
                0x01, 0x00, 0x00, 0x00, // permutation[1]
                0x10, 0x08, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00,
            ]
        );
        assert_eq!(encoded.elem_size, 2 * 3 * 4);

        let dtype = parse_datatype(&encoded.body).expect("parse");
        let Dtype::Array { base, dims } = &dtype else {
            panic!("expected an array, got {dtype:?}");
        };
        assert_eq!(dims, &vec![2, 3]);
        assert_eq!(**base, i32_dtype());
        assert_eq!(dtype.size(), Some(24));
    }

    #[test]
    fn array_rejects_degenerate_shapes() {
        assert!(array(&i32_dtype(), &[]).is_err(), "no dimensions");
        assert!(array(&i32_dtype(), &[2, 0]).is_err(), "zero extent");
        let deep: Vec<usize> = vec![1; MAX_ARRAY_DIMS + 1];
        assert!(array(&i32_dtype(), &deep).is_err(), "too deep");
    }

    /// Byte-pinned against libhdf5's `h5py.opaque_dtype(numpy.dtype('V7'))`,
    /// whose tag is `NUMPY:|V7` NUL-padded to 16 bytes.
    #[test]
    fn opaque_body_matches_libhdf5() {
        let encoded = opaque(7, "NUMPY:|V7").expect("encode");
        let mut want: Vec<u8> = vec![0x15, 0x10, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00];
        want.extend_from_slice(b"NUMPY:|V7\0\0\0\0\0\0\0");
        assert_eq!(encoded.body, want);
        assert_eq!(encoded.elem_size, 7);

        assert_eq!(
            parse_datatype(&encoded.body).expect("parse"),
            Dtype::Opaque {
                size: 7,
                tag: "NUMPY:|V7".to_string()
            }
        );
    }

    /// An exactly-8-byte tag still gets a terminator, so its span is 16 — the
    /// case where a naive `pad8(len)` would drop the NUL and merge the tag with
    /// whatever follows.
    #[test]
    fn an_eight_byte_opaque_tag_still_terminates() {
        let encoded = opaque(4, "12345678").expect("encode");
        assert_eq!(encoded.body[1], 16, "padded tag span");
        assert_eq!(encoded.body.len(), DT_PREFIX + 16);
        assert_eq!(
            parse_datatype(&encoded.body).expect("parse"),
            Dtype::Opaque {
                size: 4,
                tag: "12345678".to_string()
            }
        );
        assert!(opaque(0, "x").is_err(), "zero width");
        assert!(opaque(4, "a\0b").is_err(), "NUL in tag");
    }

    /// A bitfield keeps its width and byte order through the round trip.
    #[test]
    fn bitfield_round_trips_in_both_byte_orders() {
        for (size, order) in [
            (1usize, ByteOrder::Little),
            (4, ByteOrder::Little),
            (8, ByteOrder::Big),
        ] {
            let encoded = bitfield(size, order).expect("encode");
            assert_eq!(encoded.elem_size, size);
            assert_eq!(
                parse_datatype(&encoded.body).expect("parse"),
                Dtype::Bitfield { size, order }
            );
            assert_eq!(
                u16::from_le_bytes([encoded.body[10], encoded.body[11]]) as usize,
                size * 8,
                "bit precision"
            );
        }
        assert!(bitfield(0, ByteOrder::Little).is_err());
        assert!(bitfield(9, ByteOrder::Little).is_err());
    }

    /// A nested base type must be written in its natural length: the four bytes
    /// of padding a top-level class-0 message carries would shift every member
    /// after it.
    #[test]
    fn nested_base_types_are_unpadded() {
        assert_eq!(ElemType::I32.dt_body_size(), 16);
        assert_eq!(ElemType::I32.nested_dt_body_size(), 12);
        assert_eq!(ElemType::F64.dt_body_size(), 24);
        assert_eq!(ElemType::F64.nested_dt_body_size(), 20);

        // Two i32 members: if the base were padded, the second member's name
        // would land four bytes late and the reader would see garbage.
        let encoded =
            compound(&[field("a", 0, i32_dtype()), field("b", 4, i32_dtype())], 8).expect("encode");
        let Dtype::Compound { fields, .. } = parse_datatype(&encoded.body).expect("parse") else {
            panic!("expected a compound");
        };
        assert_eq!(fields[1].name, "b");
    }

    // -----------------------------------------------------------------------
    // Nested types
    // -----------------------------------------------------------------------

    fn vlen_str(charset: Charset) -> Dtype {
        Dtype::String {
            fixed_len: None,
            charset,
        }
    }

    fn array_of(base: Dtype, dims: &[usize]) -> Dtype {
        Dtype::Array {
            base: Box::new(base),
            dims: dims.to_vec(),
        }
    }

    fn vlen_of(base: Dtype) -> Dtype {
        Dtype::VarLen {
            base: Box::new(base),
        }
    }

    fn enum_of(size: usize, order: ByteOrder, members: &[(&str, i64)]) -> Dtype {
        Dtype::Enum {
            base: Box::new(Dtype::Int {
                size,
                signed: size == 1,
                order,
            }),
            members: members.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
        }
    }

    fn encode(dtype: &Dtype) -> Vec<u8> {
        let body = encode_dtype(dtype).expect("encode").body;
        assert_eq!(&parse_datatype(&body).expect("parse"), dtype);
        body
    }

    fn unhex(text: &str) -> Vec<u8> {
        let digits: Vec<u32> = text.chars().filter_map(|c| c.to_digit(16)).collect();
        digits.chunks(2).map(|d| (d[0] * 16 + d[1]) as u8).collect()
    }

    /// The bodies h5py 3.16 / libhdf5 2.0.0 encodes for the same numpy types.
    #[test]
    fn nested_bodies_match_libhdf5() {
        const LE: ByteOrder = ByteOrder::Little;
        let f32_dtype = Dtype::Float { size: 4, order: LE };
        let i16_dtype = Dtype::Int {
            size: 2,
            signed: true,
            order: LE,
        };
        let dims = "00000000 00000000 00000000 00000000 00000000 00000000 00000000";

        // [('a','<i4'), ('n',[('x','<f4'),('y','<f4')])]
        let pair = Dtype::Compound {
            fields: vec![
                field("x", 0, f32_dtype.clone()),
                field("y", 4, f32_dtype.clone()),
            ],
            size: 8,
        };
        let f4 = "11201f00 04000000 00002000 17080017 7f000000";
        let i4 = "10080000 04000000 00002000";
        assert_eq!(
            encode(&Dtype::Compound {
                fields: vec![field("a", 0, i32_dtype()), field("n", 4, pair)],
                size: 12
            }),
            unhex(&format!(
                "16020000 0c000000 61000000 00000000 00000000 {dims} {i4}
                 6e000000 00000000 04000000 {dims}
                 16020000 08000000 78000000 00000000 00000000 {dims} {f4}
                 79000000 00000000 04000000 {dims} {f4}"
            ))
        );

        // [('a','<i4'), ('v','<f8',(3,))]: an array makes the compound version 2.
        assert_eq!(
            encode(&Dtype::Compound {
                fields: vec![
                    field("a", 0, i32_dtype()),
                    field("v", 4, array_of(f64_dtype(), &[3])),
                ],
                size: 28
            }),
            unhex(&format!(
                "26020000 1c000000 61000000 00000000 00000000 {i4}
                 76000000 00000000 04000000 2a000000 18000000 01000000 03000000 00000000
                 11203f00 08000000 00004000 340b0034 ff030000"
            ))
        );

        // An array of [('x','<f4'),('y','<i2')]: the base stays version 1.
        let odd = Dtype::Compound {
            fields: vec![field("x", 0, f32_dtype), field("y", 4, i16_dtype)],
            size: 6,
        };
        assert_eq!(
            encode(&array_of(odd, &[2])),
            unhex(&format!(
                "2a000000 0c000000 01000000 02000000 00000000
                 16020000 06000000 78000000 00000000 00000000 {dims} {f4}
                 79000000 00000000 04000000 {dims} 10080000 02000000 00001000"
            ))
        );

        // A sequence of [('v','<i4',(2,))] takes the version of its base.
        assert_eq!(
            encode(&vlen_of(Dtype::Compound {
                fields: vec![field("v", 0, array_of(i32_dtype(), &[2]))],
                size: 8
            })),
            unhex(&format!(
                "29000000 10000000 26010000 08000000 76000000 00000000 00000000
                 2a000000 08000000 01000000 02000000 00000000 {i4}"
            ))
        );

        // [('b','?',(2,)), ('e',enum{'A':1}), ('o','V3')]: the enumerations are
        // raised with the compound, the opaque type is not.
        let boolean = enum_of(1, LE, &[("FALSE", 0), ("TRUE", 1)]);
        let mixed = encode(&Dtype::Compound {
            fields: vec![
                field("b", 0, array_of(boolean, &[2])),
                field("e", 2, enum_of(1, LE, &[("A", 1)])),
                field(
                    "o",
                    3,
                    Dtype::Opaque {
                        size: 3,
                        tag: String::new(),
                    },
                ),
            ],
            size: 6,
        });
        let want = unhex(
            "26030000 06000000 62000000 00000000 00000000
                 2a000000 02000000 01000000 02000000 00000000
                 28020000 01000000 10080000 01000000 00000800
                 46414c53 45000000 54525545 00000000 0001
                 65000000 00000000 02000000 28010000 01000000 10080000 01000000 00000800
                 41000000 00000000 01 6f000000 00000000 03000000 15",
        );
        assert_eq!(mixed[..want.len()], want);
    }

    #[test]
    fn atomic_and_enum_bodies_match_libhdf5() {
        assert_eq!(
            encode(&enum_of(2, ByteOrder::Big, &[("A", 1), ("BB", 60000)])),
            unhex(
                "18020000 02000000 10010000 02000000 00001000
                 41000000 00000000 42420000 00000000 0001ea60"
            )
        );
        for (ref_type, want) in [
            (RefType::Object, "17000000 08000000"),
            (RefType::Region, "17010000 0c000000"),
        ] {
            assert_eq!(encode(&Dtype::Reference { ref_type }), unhex(want));
        }
        assert_eq!(
            encode(&vlen_str(Charset::Utf8)),
            unhex("19010100 10000000 10000000 01000000 00000800")
        );
        assert_eq!(
            encode(&vlen_str(Charset::Ascii)),
            unhex("19010000 10000000 10000000 01000000 00000800")
        );
        assert_eq!(
            encode(&Dtype::String {
                fixed_len: Some(5),
                charset: Charset::Utf8
            }),
            unhex("13110000 05000000")
        );
        assert_eq!(
            encode(&enum_of(1, ByteOrder::Little, &[("FALSE", 0), ("TRUE", 1)])),
            {
                let mut body = vec![0; ElemType::Bool.nested_dt_body_size()];
                write_nested_datatype_body(&mut body, 0, ElemType::Bool).expect("boolean");
                body
            }
        );
    }

    #[test]
    fn integers_of_every_width_keep_their_type() {
        for size in 1..=8 {
            for order in [ByteOrder::Little, ByteOrder::Big] {
                for signed in [true, false] {
                    encode(&Dtype::Int {
                        size,
                        signed,
                        order,
                    });
                }
            }
        }
        for size in [0, 9, 16] {
            assert!(encode_dtype(&Dtype::Int {
                size,
                signed: true,
                order: ByteOrder::Little
            })
            .is_err());
        }
        for size in [0, 1, 3, 10, 16] {
            assert!(encode_dtype(&Dtype::Float {
                size,
                order: ByteOrder::Little
            })
            .is_err());
        }
    }

    #[test]
    fn enumerations_are_checked() {
        const LE: ByteOrder = ByteOrder::Little;
        let refused = |dtype: &Dtype, want: &str| {
            let err = encode_dtype(dtype).expect_err(want).to_string();
            assert!(err.contains(want), "{err}");
        };
        refused(&enum_of(2, LE, &[]), "at least one member");
        refused(&enum_of(2, LE, &[("A", 1), ("A", 2)]), "two members named");
        refused(&enum_of(2, LE, &[("A", 1), ("B", 1)]), "like one before it");
        refused(&enum_of(2, LE, &[("", 1)]), "must not be empty");
        refused(&enum_of(2, LE, &[("A", 65536)]), "does not fit");
        refused(&enum_of(2, LE, &[("A", -1)]), "does not fit");
        refused(&enum_of(1, LE, &[("A", 128)]), "does not fit");
        refused(
            &Dtype::Enum {
                base: Box::new(f64_dtype()),
                members: vec![("A".into(), 1)],
            },
            "over an integer type",
        );
        // Every value of a 64-bit unsigned base has a form.
        encode(&enum_of(8, ByteOrder::Big, &[("MAX", -1), ("ZERO", 0)]));
        encode(&enum_of(3, ByteOrder::Big, &[("MAX", 0xFF_FFFF)]));
    }

    #[test]
    fn depth_and_size_are_bounded() {
        let nested = |levels: usize| (0..levels).fold(i32_dtype(), |t, _| vlen_of(t));
        assert!(encode_dtype(&nested(MAX_DTYPE_DEPTH)).is_ok());
        let err = encode_dtype(&nested(MAX_DTYPE_DEPTH + 1)).expect_err("too deep");
        assert!(format!("{err}").contains("nested more than"), "{err}");

        let wide = |n: usize| Dtype::Compound {
            fields: (0..n)
                .map(|i| field(&format!("m{i:05}"), i * 4, i32_dtype()))
                .collect(),
            size: n * 4,
        };
        // 8 bytes, then 52 per member.
        assert!(encode_dtype(&wide(1260)).is_ok());
        let err = encode_dtype(&wide(1261)).expect_err("over 64 KiB");
        assert!(format!("{err}").contains("65528"), "{err}");
    }
}
