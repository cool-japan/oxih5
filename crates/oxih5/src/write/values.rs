//! Values of any datatype, and their encoding as element data.

use oxih5_core::{f32_to_f16, ByteOrder, Dtype, OxiH5Error, RefType};
use oxih5_format::values::RegionSelection;

use super::dtype::{enum_value_bytes, int_bytes};
use super::elem::VLEN_REF_SIZE;
use super::refs::{HeapObject, Patch, PatchTarget, PatchedBytes, ValueRefs};
use super::selection;
use super::tree::split_path;

/// One value to write, of any datatype.
///
/// Used by [`FileWriter::create_dataset_from_values`] and
/// [`FileWriter::write_attr_values`], which take a [`Dtype`] and one value per
/// element.  A value has to match its datatype; nothing is converted except the
/// width and byte order of numbers, and a number that does not fit is refused.
///
/// | Datatype | Value |
/// |---|---|
/// | [`Dtype::Int`] | [`Int`](Self::Int) or [`Uint`](Self::Uint), in range |
/// | [`Dtype::Float`] | [`Float`](Self::Float), rounded to the nearest number of the type |
/// | [`Dtype::Bitfield`] | [`Uint`](Self::Uint), in range |
/// | [`Dtype::String`] | [`Str`](Self::Str) |
/// | [`Dtype::Opaque`] | [`Bytes`](Self::Bytes) of the exact size |
/// | [`Dtype::Enum`] | [`Enum`](Self::Enum) or [`EnumName`](Self::EnumName) of a member |
/// | [`Dtype::Compound`] | [`Compound`](Self::Compound) with every field, in any order |
/// | [`Dtype::Array`] | [`Sequence`](Self::Sequence) of all elements in row-major order, whatever the number of dimensions |
/// | [`Dtype::VarLen`] | [`Sequence`](Self::Sequence) of any length |
/// | [`Dtype::Reference`] to objects | [`ObjectRef`](Self::ObjectRef) or [`NullRef`](Self::NullRef) |
/// | [`Dtype::Reference`] to regions | [`RegionRef`](Self::RegionRef) or [`NullRef`](Self::NullRef) |
///
/// An array or sequence of one-byte integers also takes [`Bytes`](Self::Bytes),
/// which are stored as they are.
///
/// [`FileWriter::create_dataset_from_values`]: crate::FileWriter::create_dataset_from_values
/// [`FileWriter::write_attr_values`]: crate::FileWriter::write_attr_values
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum WriteValue {
    /// An integer.
    Int(i64),
    /// An unsigned integer, or the bits of a bitfield.
    Uint(u64),
    /// A floating-point number.
    Float(f64),
    /// A string without NUL characters.
    ///
    /// A fixed-length string type takes at most that many bytes of UTF-8 and is
    /// padded with NULs.  A type that declares ASCII takes only ASCII.
    Str(String),
    /// Raw bytes.
    Bytes(Vec<u8>),
    /// The elements of an array or of a variable-length sequence.
    Sequence(Vec<WriteValue>),
    /// The fields of a compound value by name.
    Compound(Vec<(String, WriteValue)>),
    /// An enumeration member by its number.
    Enum(i64),
    /// An enumeration member by its name.
    EnumName(String),
    /// A reference to the dataset or group at this path of the same file, with
    /// or without a leading `/`; `"/"` is the root group.
    ///
    /// The object may be created after the reference.  Whether it exists is
    /// checked when the file is built.
    ObjectRef(String),
    /// A reference to some elements of a dataset of the same file.
    ///
    /// Whether the dataset exists and the selection fits its shape is checked
    /// when the file is built.  Blocks of a hyperslab that overlap select the
    /// elements they share once.
    RegionRef {
        /// Path of the dataset, as in [`Self::ObjectRef`].
        path: String,
        /// The selected elements.
        selection: RegionSelection,
    },
    /// An object or region reference that points nowhere.
    NullRef,
}

macro_rules! value_from {
    ($($variant:ident($wide:ty): $($narrow:ty),+;)+) => {$($(
        impl From<$narrow> for WriteValue {
            fn from(value: $narrow) -> Self {
                Self::$variant(<$wide>::from(value))
            }
        }
    )+)+};
}

value_from! {
    Int(i64): i8, i16, i32, i64;
    Uint(u64): u8, u16, u32, u64;
    Float(f64): f32, f64;
    Str(String): &str, String;
}

impl WriteValue {
    /// What kind of value this is, for messages.
    fn kind(&self) -> &'static str {
        match self {
            WriteValue::Int(_) => "an integer",
            WriteValue::Uint(_) => "an unsigned integer",
            WriteValue::Float(_) => "a floating-point number",
            WriteValue::Str(_) => "a string",
            WriteValue::Bytes(_) => "bytes",
            WriteValue::Sequence(_) => "a sequence",
            WriteValue::Compound(_) => "a compound value",
            WriteValue::Enum(_) => "an enumeration number",
            WriteValue::EnumName(_) => "an enumeration name",
            WriteValue::ObjectRef(_) => "an object reference",
            WriteValue::RegionRef { .. } => "a region reference",
            WriteValue::NullRef => "a null reference",
        }
    }
}

// ---------------------------------------------------------------------------
// Errors that say where
// ---------------------------------------------------------------------------

/// Why a value cannot be written, and where in it.
struct ValueError {
    /// The way to the value, innermost step first: `.field` or `[index]`.
    steps: Vec<String>,
    message: String,
}

impl From<String> for ValueError {
    fn from(message: String) -> Self {
        Self {
            steps: Vec::new(),
            message,
        }
    }
}

impl ValueError {
    /// Add the step that led here.
    fn at(mut self, step: String) -> Self {
        self.steps.push(step);
        self
    }

    fn into_error(self, what: &str) -> OxiH5Error {
        let place: String = self.steps.iter().rev().map(String::as_str).collect();
        OxiH5Error::Format(format!("{what}: value{place}: {}", self.message))
    }
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// Encode one value per element.
///
/// `dtype` must have passed [`super::dtype::encode_dtype`], whose limits keep
/// the recursion here and the sizes in bounds.
///
/// # Errors
///
/// Returns `OxiH5Error::Format`, naming `what` and the place in the value, for
/// the first value that does not match the datatype.
pub(super) fn encode_values(
    what: &str,
    dtype: &Dtype,
    values: &[WriteValue],
) -> Result<(Vec<u8>, ValueRefs), OxiH5Error> {
    let mut heap = Vec::new();
    let data = encode_elements(dtype, values, &mut heap).map_err(|error| error.into_error(what))?;
    let refs = ValueRefs {
        patches: data.patches,
        heap,
    };
    Ok((data.bytes, refs))
}

/// On-disk size of one element.
fn size_of(dtype: &Dtype) -> Result<usize, String> {
    dtype
        .stored_size()
        .ok_or_else(|| format!("the size of {dtype} overflows"))
}

/// Encode consecutive elements into bytes of their own.
fn encode_elements(
    dtype: &Dtype,
    values: &[WriteValue],
    heap: &mut Vec<HeapObject>,
) -> Result<PatchedBytes, ValueError> {
    let size = size_of(dtype)?;
    let total = size
        .checked_mul(values.len())
        .ok_or_else(|| format!("{} elements of {size} bytes overflow", values.len()))?;
    let mut out = PatchedBytes {
        bytes: vec![0; total],
        patches: Vec::new(),
    };
    for (index, value) in values.iter().enumerate() {
        put(dtype, value, index * size, &mut out, heap).map_err(|e| e.at(format!("[{index}]")))?;
    }
    Ok(out)
}

/// Encode one value at byte `pos` of `out`.
fn put(
    dtype: &Dtype,
    value: &WriteValue,
    pos: usize,
    out: &mut PatchedBytes,
    heap: &mut Vec<HeapObject>,
) -> Result<(), ValueError> {
    let mismatch = || ValueError::from(format!("{} is not a value of {dtype}", value.kind()));
    match dtype {
        Dtype::Int {
            size,
            signed,
            order,
        } => {
            let bytes = match value {
                WriteValue::Int(v) => encode_int(i128::from(*v), *size, *signed, *order),
                WriteValue::Uint(v) => encode_int(i128::from(*v), *size, *signed, *order),
                _ => return Err(mismatch()),
            };
            copy_to(out, pos, &bytes?)?;
        }
        Dtype::Bitfield { size, order } => {
            let WriteValue::Uint(v) = value else {
                return Err(mismatch());
            };
            let bytes = encode_int(i128::from(*v), *size, false, *order)?;
            copy_to(out, pos, &bytes)?;
        }
        Dtype::Float { size, order } => {
            let WriteValue::Float(v) = value else {
                return Err(mismatch());
            };
            copy_to(out, pos, &encode_float(*v, *size, *order)?)?;
        }
        Dtype::String { fixed_len, charset } => {
            let WriteValue::Str(text) = value else {
                return Err(mismatch());
            };
            if text.contains('\0') {
                return Err(ValueError::from(
                    "the string holds a NUL character, at which a reader would cut it off"
                        .to_string(),
                ));
            }
            if *charset == oxih5_core::Charset::Ascii && !text.is_ascii() {
                return Err(ValueError::from(format!(
                    "the string {text:?} is not ASCII, which the datatype declares"
                )));
            }
            match fixed_len {
                Some(len) if text.len() > *len => {
                    return Err(ValueError::from(format!(
                        "the string is {} bytes long, over the {len} of the datatype",
                        text.len()
                    )));
                }
                Some(_) => copy_to(out, pos, text.as_bytes())?,
                None => {
                    let characters = PatchedBytes {
                        bytes: text.as_bytes().to_vec(),
                        patches: Vec::new(),
                    };
                    put_sequence(text.len(), characters, pos, out, heap)?;
                }
            }
        }
        Dtype::Opaque { size, .. } => {
            let WriteValue::Bytes(bytes) = value else {
                return Err(mismatch());
            };
            copy_to(out, pos, exactly(bytes, *size)?)?;
        }
        Dtype::Enum { base, members } => {
            let member = match value {
                WriteValue::Enum(number) => members.iter().find(|(_, v)| v == number),
                WriteValue::EnumName(name) => members.iter().find(|(n, _)| n == name),
                _ => return Err(mismatch()),
            };
            let Some((_, number)) = member else {
                return Err(ValueError::from(match value {
                    WriteValue::EnumName(name) => format!("the enumeration has no member '{name}'"),
                    WriteValue::Enum(v) => format!("the enumeration has no member with value {v}"),
                    _ => return Err(mismatch()),
                }));
            };
            let bytes = enum_value_bytes(base, *number)
                .ok_or_else(|| format!("{number} does not fit {base}"))?;
            copy_to(out, pos, &bytes)?;
        }
        Dtype::Array { base, dims } => {
            let count = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| "the array overflows".to_string())?;
            match value {
                WriteValue::Sequence(items) => {
                    if items.len() != count {
                        return Err(ValueError::from(format!(
                            "{} elements for an array of shape {dims:?}, which has {count}",
                            items.len()
                        )));
                    }
                    let size = size_of(base)?;
                    for (index, item) in items.iter().enumerate() {
                        put(base, item, pos + index * size, out, heap)
                            .map_err(|e| e.at(format!("[{index}]")))?;
                    }
                }
                WriteValue::Bytes(bytes) if is_byte(base) => {
                    copy_to(out, pos, exactly(bytes, count)?)?;
                }
                _ => return Err(mismatch()),
            }
        }
        Dtype::VarLen { base } => {
            let (count, elements) = match value {
                WriteValue::Sequence(items) => (items.len(), encode_elements(base, items, heap)?),
                WriteValue::Bytes(bytes) if is_byte(base) => {
                    let elements = PatchedBytes {
                        bytes: bytes.clone(),
                        patches: Vec::new(),
                    };
                    (bytes.len(), elements)
                }
                _ => return Err(mismatch()),
            };
            put_sequence(count, elements, pos, out, heap)?;
        }
        Dtype::Compound { fields, .. } => {
            let WriteValue::Compound(given) = value else {
                return Err(mismatch());
            };
            for (at, (name, _)) in given.iter().enumerate() {
                // Fields usually come in the order of the datatype.
                let in_order = fields.get(at).is_some_and(|f| f.name == *name);
                if !in_order && !fields.iter().any(|f| f.name == *name) {
                    return Err(ValueError::from(format!(
                        "the datatype has no field '{name}'"
                    )));
                }
            }
            for (at, field) in fields.iter().enumerate() {
                let item = given
                    .get(at)
                    .filter(|(name, _)| *name == field.name)
                    .or_else(|| given.iter().find(|(name, _)| *name == field.name));
                let Some((_, item)) = item else {
                    return Err(ValueError::from(format!(
                        "the field '{}' is missing",
                        field.name
                    )));
                };
                put(&field.dtype, item, pos + field.offset, out, heap)
                    .map_err(|e| e.at(format!(".{}", field.name)))?;
            }
            // All names are known and every field was found, so more values
            // than fields means that a name came twice.
            if given.len() != fields.len() {
                return Err(ValueError::from(format!(
                    "{} values for the {} fields of the datatype: a field is given twice",
                    given.len(),
                    fields.len()
                )));
            }
        }
        Dtype::Reference { ref_type } => match (ref_type, value) {
            // libhdf5 stores a null reference of either kind as zeros.
            (_, WriteValue::NullRef) => {}
            (RefType::Object, WriteValue::ObjectRef(path)) => {
                let target = PatchTarget::ObjectAddress(object_path(path)?);
                out.patches.push(Patch { pos, target });
            }
            (RefType::Region, WriteValue::RegionRef { path, selection }) => {
                selection::check(selection)?;
                let object = HeapObject::Region {
                    dataset: object_path(path)?,
                    selection: selection.clone(),
                };
                push_heap_id(object, pos, out, heap);
            }
            _ => return Err(mismatch()),
        },
    }
    Ok(())
}

/// Store the elements of a variable-length value in the heap, and the reference
/// to them at `pos`: number of elements (4 bytes), then the heap ID.
///
/// An empty value has no heap object; its reference is all zeros.
fn put_sequence(
    count: usize,
    elements: PatchedBytes,
    pos: usize,
    out: &mut PatchedBytes,
    heap: &mut Vec<HeapObject>,
) -> Result<(), ValueError> {
    if count == 0 {
        return Ok(());
    }
    let count = u32::try_from(count)
        .map_err(|_| format!("{count} elements are more than a sequence can have"))?;
    copy_to(out, pos, &count.to_le_bytes())?;
    const ID_AT: usize = VLEN_REF_SIZE - 12;
    push_heap_id(HeapObject::Data(elements), pos + ID_AT, out, heap);
    Ok(())
}

/// Add a heap object, and the patch for its 12-byte ID at `pos`.
fn push_heap_id(
    object: HeapObject,
    pos: usize,
    out: &mut PatchedBytes,
    heap: &mut Vec<HeapObject>,
) {
    let target = PatchTarget::HeapId(heap.len());
    heap.push(object);
    out.patches.push(Patch { pos, target });
}

/// Copy a value's bytes to their place.
fn copy_to(out: &mut PatchedBytes, pos: usize, bytes: &[u8]) -> Result<(), String> {
    out.bytes
        .get_mut(pos..pos + bytes.len())
        .ok_or_else(|| format!("internal writer error: no room for a value at byte {pos}"))?
        .copy_from_slice(bytes);
    Ok(())
}

fn exactly(bytes: &[u8], size: usize) -> Result<&[u8], String> {
    if bytes.len() == size {
        Ok(bytes)
    } else {
        Err(format!(
            "{} bytes where the datatype has {size}",
            bytes.len()
        ))
    }
}

fn is_byte(dtype: &Dtype) -> bool {
    matches!(dtype, Dtype::Int { size: 1, .. })
}

/// Check a path and leave out its leading `/`.
fn object_path(path: &str) -> Result<String, String> {
    match split_path(path) {
        Ok(segments) => Ok(segments.join("/")),
        Err(OxiH5Error::Format(message)) => Err(message),
        Err(other) => Err(other.to_string()),
    }
}

fn encode_int(value: i128, size: usize, signed: bool, order: ByteOrder) -> Result<Vec<u8>, String> {
    let bits = 8 * size.min(8);
    let (low, high) = if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    };
    if value < low || value > high {
        return Err(format!(
            "{value} is out of range: the datatype holds {low} to {high}"
        ));
    }
    Ok(int_bytes(value as u64, size, order))
}

fn encode_float(value: f64, size: usize, order: ByteOrder) -> Result<Vec<u8>, String> {
    let (mut bytes, infinite) = match size {
        2 => {
            let bits = f32_to_f16(to_f32_odd(value));
            (bits.to_le_bytes().to_vec(), bits & 0x7FFF == 0x7C00)
        }
        4 => {
            let narrow = value as f32;
            (narrow.to_le_bytes().to_vec(), narrow.is_infinite())
        }
        8 => (value.to_le_bytes().to_vec(), value.is_infinite()),
        _ => return Err(format!("no floating-point format of {size} bytes")),
    };
    if infinite && value.is_finite() {
        return Err(format!(
            "{value} is out of range for a {}-bit floating-point number",
            size * 8
        ));
    }
    if order == ByteOrder::Big {
        bytes.reverse();
    }
    Ok(bytes)
}

/// Round to `f32` so that rounding the result again gives the right number.
///
/// Rounding to the nearest twice can go wrong when the first step lands on a tie
/// of the second.  "Round to odd" keeps the fact that something was cut off in
/// the last bit, where no tie of a shorter format can be.
fn to_f32_odd(value: f64) -> f32 {
    let nearest = value as f32;
    if value.is_nan() || f64::from(nearest) == value {
        return nearest;
    }
    let bits = nearest.to_bits();
    let toward_zero = if f64::from(nearest).abs() > value.abs() {
        bits - 1
    } else {
        bits
    };
    f32::from_bits(toward_zero | 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxih5_core::{Charset, CompoundField};

    const LE: ByteOrder = ByteOrder::Little;
    const BE: ByteOrder = ByteOrder::Big;

    fn int(size: usize, signed: bool, order: ByteOrder) -> Dtype {
        Dtype::Int {
            size,
            signed,
            order,
        }
    }

    fn bytes_of(dtype: &Dtype, value: WriteValue) -> Vec<u8> {
        let (bytes, refs) = encode_values("test", dtype, &[value]).expect("encode");
        assert!(refs.patches.is_empty() && refs.heap.is_empty());
        bytes
    }

    fn message(dtype: &Dtype, value: WriteValue) -> String {
        encode_values("test", dtype, &[value])
            .expect_err("must be refused")
            .to_string()
    }

    #[test]
    fn integers_are_range_checked_at_every_width() {
        for size in 1..=8usize {
            let bits = 8 * size as u32;
            let max = i64::MAX >> (64 - bits);
            let umax = u64::MAX >> (64 - bits);
            let signed = int(size, true, LE);
            assert_eq!(
                bytes_of(&signed, WriteValue::Int(-max - 1)),
                (-max - 1).to_le_bytes()[..size]
            );
            assert_eq!(
                bytes_of(&int(size, true, BE), WriteValue::Int(max)),
                max.to_be_bytes()[8 - size..]
            );
            assert_eq!(
                bytes_of(&int(size, false, LE), WriteValue::Uint(umax)),
                umax.to_le_bytes()[..size]
            );
            assert!(message(&signed, WriteValue::Uint(max as u64 + 1)).contains("out of range"));
            assert!(message(&int(size, false, LE), WriteValue::Int(-1)).contains("out of range"));
            if size < 8 {
                assert!(message(&signed, WriteValue::Int(-max - 2)).contains("out of range"));
                assert!(message(&int(size, false, BE), WriteValue::Uint(umax + 1))
                    .contains("out of range"));
            }
        }
    }

    #[test]
    fn floats_are_rounded_once_and_range_checked() {
        let half = Dtype::Float { size: 2, order: BE };
        let single = Dtype::Float { size: 4, order: LE };
        assert_eq!(bytes_of(&half, 1.5f64.into()), [0x3E, 0x00]);
        // Just above the tie between 1 and 1 + 2^-10; as an f32 it is the tie.
        let above = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
        assert_eq!(bytes_of(&half, above.into()), [0x3C, 0x01]);
        // Just below the tie between 1 + 2^-10 and 1 + 2^-9.
        let below = 1.0 + 3.0 * 2f64.powi(-11) - 2f64.powi(-40);
        assert_eq!(bytes_of(&half, below.into()), [0x3C, 0x01]);
        assert_eq!(bytes_of(&half, (-above).into()), [0xBC, 0x01]);
        assert_eq!(bytes_of(&half, 65504.0f64.into()), [0x7B, 0xFF]);
        assert_eq!(bytes_of(&half, f64::INFINITY.into()), [0x7C, 0x00]);
        assert_eq!(bytes_of(&half, 1e-300f64.into()), [0x00, 0x00]);
        assert!(message(&half, 65520.0f64.into()).contains("16-bit"));
        assert!(message(&half, 1e300f64.into()).contains("16-bit"));
        assert!(message(&single, 1e39f64.into()).contains("32-bit"));
        assert_eq!(
            bytes_of(&single, f64::NEG_INFINITY.into()),
            f32::NEG_INFINITY.to_le_bytes()
        );
        let nan = bytes_of(&half, f64::NAN.into());
        assert!(oxih5_core::f16_to_f32(u16::from_be_bytes([nan[0], nan[1]])).is_nan());
    }

    #[test]
    fn errors_name_the_place() {
        let inner = Dtype::Compound {
            fields: vec![CompoundField {
                name: "tags".into(),
                offset: 0,
                dtype: Dtype::VarLen {
                    base: Box::new(Dtype::String {
                        fixed_len: Some(3),
                        charset: Charset::Ascii,
                    }),
                },
            }],
            size: 16,
        };
        let row = |tag: &str| {
            WriteValue::Compound(vec![(
                "tags".into(),
                WriteValue::Sequence(vec!["ok".into(), tag.into()]),
            )])
        };
        let err = encode_values("dataset '/d'", &inner, &[row("abc"), row("long")])
            .expect_err("too long")
            .to_string();
        assert!(
            err.contains("dataset '/d': value[1].tags[1]: the string is 4 bytes long"),
            "{err}"
        );
        assert!(message(&inner, row("é")).contains("not ASCII"));
        assert!(message(&inner, row("a\0b")).contains("NUL"));

        let field = |name: &str| (name.to_string(), WriteValue::Sequence(vec![]));
        let compound =
            |names: &[&str]| WriteValue::Compound(names.iter().map(|n| field(n)).collect());
        assert!(message(&inner, compound(&[])).contains("'tags' is missing"));
        assert!(message(&inner, compound(&["tags", "x"])).contains("no field 'x'"));
        assert!(message(&inner, compound(&["tags", "tags"])).contains("given twice"));
        assert!(message(&inner, WriteValue::Int(1)).contains("an integer is not a value of"));
    }

    #[test]
    fn enums_arrays_and_opaque_values_are_checked() {
        let members = vec![("LOW".to_string(), 1), ("HIGH".to_string(), 300)];
        let level = Dtype::Enum {
            base: Box::new(int(2, false, BE)),
            members,
        };
        assert_eq!(
            bytes_of(&level, WriteValue::EnumName("HIGH".into())),
            [1, 44]
        );
        assert_eq!(bytes_of(&level, WriteValue::Enum(1)), [0, 1]);
        assert!(message(&level, WriteValue::Enum(2)).contains("value 2"));
        assert!(message(&level, WriteValue::EnumName("MID".into())).contains("'MID'"));
        assert!(message(&level, WriteValue::Int(1)).contains("not a value"));

        let grid = Dtype::Array {
            base: Box::new(int(1, false, LE)),
            dims: vec![2, 2],
        };
        assert_eq!(
            bytes_of(&grid, WriteValue::Bytes(vec![1, 2, 3, 4])),
            [1, 2, 3, 4]
        );
        let three = WriteValue::Sequence(vec![1u8.into(), 2u8.into(), 3u8.into()]);
        assert!(message(&grid, three).contains("3 elements for an array of shape [2, 2]"));

        let opaque = Dtype::Opaque {
            size: 2,
            tag: String::new(),
        };
        assert!(message(&opaque, WriteValue::Bytes(vec![1])).contains("1 bytes where"));
    }

    /// A sequence in a sequence: the outer heap object holds the inner heap ID.
    #[test]
    fn nested_sequences_become_heap_objects_with_patches() {
        let nested = Dtype::VarLen {
            base: Box::new(Dtype::VarLen {
                base: Box::new(int(1, false, LE)),
            }),
        };
        let value = WriteValue::Sequence(vec![
            WriteValue::Sequence(vec![]),
            WriteValue::Bytes(vec![7, 8, 9]),
        ]);
        let (bytes, refs) = encode_values("test", &nested, &[value]).expect("encode");
        assert_eq!(bytes[..4], [2, 0, 0, 0]);
        assert_eq!(bytes[4..], [0; 12]);
        assert_eq!(
            refs.patches,
            [Patch {
                pos: 4,
                target: PatchTarget::HeapId(1)
            }]
        );
        let [HeapObject::Data(inner), HeapObject::Data(outer)] = &refs.heap[..] else {
            panic!("two data objects: {:?}", refs.heap);
        };
        assert_eq!(inner.bytes, [7, 8, 9]);
        assert_eq!(outer.bytes.len(), 32);
        assert_eq!(outer.bytes[16..20], [3, 0, 0, 0]);
        assert_eq!(
            outer.patches,
            [Patch {
                pos: 20,
                target: PatchTarget::HeapId(0)
            }]
        );
    }
}
