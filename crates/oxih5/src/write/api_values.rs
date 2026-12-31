//! `FileWriter` entry points that take values of any datatype.
//!
//! The other entry points take the element bytes, or cover one datatype each.
//! These take a [`Dtype`] and [`WriteValue`]s, and so reach every datatype the
//! reader can represent — in particular the ones whose stored form holds file
//! addresses, which no caller could supply as bytes: references, and
//! variable-length values anywhere inside another type.

use oxih5_format::numbers::StoredNumbers;
use std::collections::HashSet;

use oxih5_core::{Dtype, OxiH5Error};
use oxih5_format::datatype::parse_datatype;

use super::dtype::{encode_dtype, enum_value_bytes, EncodedDtype};
use super::elem::{
    dtype_to_elem_type, write_datatype_body, AttrDesc, AttrKind, ElemType, EncodedAttr,
    FILL_VALUE_SENTINEL_NAME,
};
use super::refs::ValueRefs;
use super::tree::{attrs_mut, dataset_mut, insertion_point, DatasetDesc, Storage};
use super::values::{encode_values, WriteValue};
use super::{checked_byte_len, pad8, FileWriter};

/// Most dimensions a dataspace can have (`H5S_MAX_RANK`).
pub(super) const MAX_RANK: usize = 32;

/// Check a shape and the number of values given for it.
///
/// # Errors
///
/// Returns `OxiH5Error::Format`, naming `what`, if the shape has too many
/// dimensions, overflows, or has a different number of elements.
fn check_count(
    what: &str,
    encoded: &EncodedDtype,
    shape: &[usize],
    count: usize,
) -> Result<(), OxiH5Error> {
    checked_byte_len(what, shape, encoded.elem_size)?;
    let expected = checked_byte_len(what, shape, 1)?;
    if count != expected {
        return Err(OxiH5Error::Format(format!(
            "{what}: {count} values for the shape {shape:?}, which has {expected} elements"
        )));
    }
    Ok(())
}

/// Put what an error is about in front of it.
pub(super) fn about(what: &str, error: OxiH5Error) -> OxiH5Error {
    match error {
        OxiH5Error::Format(message) => OxiH5Error::Format(format!("{what}: {message}")),
        other => other,
    }
}

impl FileWriter {
    /// Create a dataset of any datatype from one value per element.
    ///
    /// `values` are in row-major order of `shape`; an empty `shape` makes a
    /// scalar dataset.  [`WriteValue`] says which value goes with which
    /// datatype.  Nesting is free: compounds in compounds, arrays of compounds,
    /// sequences of strings, references inside any of them.
    ///
    /// ```no_run
    /// use oxih5::{
    ///     Charset, CompoundField, Dtype, FileWriter, RefType, RegionSelection, WriteValue,
    /// };
    ///
    /// let text = Dtype::String { fixed_len: None, charset: Charset::Utf8 };
    /// let run = Dtype::Compound {
    ///     fields: vec![
    ///         CompoundField { name: "comment".into(), offset: 0, dtype: text },
    ///         CompoundField {
    ///             name: "peak".into(),
    ///             offset: 16, // a variable-length value takes 16 bytes
    ///             dtype: Dtype::Reference { ref_type: RefType::Region },
    ///         },
    ///     ],
    ///     size: 28, // a region reference takes 12
    /// };
    /// let mut w = FileWriter::new();
    /// w.write_dataset_f64("signal", &[0.0, 9.5, 9.0, 0.5], &[4])?;
    /// w.create_dataset_from_values(
    ///     "runs",
    ///     &run,
    ///     &[1],
    ///     &[WriteValue::Compound(vec![
    ///         ("comment".into(), "first light".into()),
    ///         ("peak".into(), WriteValue::RegionRef {
    ///             path: "signal".into(),
    ///             selection: RegionSelection::Hyperslab(vec![(1, 2)]),
    ///         }),
    ///     ])],
    /// )?;
    /// w.build(std::env::temp_dir().join("runs.h5"))?;
    /// # Ok::<(), oxih5::OxiH5Error>(())
    /// ```
    ///
    /// A dataset whose elements hold references or variable-length values cannot
    /// be made compact.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the datatype cannot be described in HDF5
    /// (its message is limited to 64 KiB), if the number of values does not
    /// match `shape`, if a value does not match the datatype — the message says
    /// where, as in `value[3].tags[1]` — or if `path` is malformed or taken.
    /// Targets of references are checked by [`Self::build`].
    pub fn create_dataset_from_values(
        &mut self,
        path: &str,
        dtype: &Dtype,
        shape: &[usize],
        values: &[WriteValue],
    ) -> Result<&mut Self, OxiH5Error> {
        let what = format!("dataset '{path}'");
        let encoded = encode_dtype(dtype).map_err(|e| about(&what, e))?;
        check_count(&what, &encoded, shape, values.len())?;
        let (raw, refs) = encode_values(&what, dtype, values)?;
        self.add_value_dataset(path, dtype, encoded, shape, raw, refs)
    }

    /// Insert a dataset whose elements are encoded and checked.
    pub(super) fn add_value_dataset(
        &mut self,
        path: &str,
        dtype: &Dtype,
        encoded: EncodedDtype,
        shape: &[usize],
        raw: Vec<u8>,
        refs: ValueRefs,
    ) -> Result<&mut Self, OxiH5Error> {
        // A plain number is stored as every other entry point stores it, so
        // that the typed `set_fill_value_*` methods know it too.
        let (elem_type, encoded) = match dtype_to_elem_type(dtype) {
            Ok(elem_type) => (elem_type, None),
            Err(_) => (ElemType::U8, Some(encoded)),
        };
        let (parent, name) = insertion_point(&mut self.root, path, "dataset")?;
        parent.push_dataset(DatasetDesc {
            name: name.to_string(),
            raw,
            shape: shape.to_vec(),
            elem_type,
            dtype: encoded,
            attrs: Vec::new(),
            storage: Storage::Contiguous,
            filter: None,
            vlen_strings: None,
            vlen_seqs: None,
            refs,
            creation_order: 0,
        });
        Ok(self)
    }

    /// Create an **enumeration** dataset at `path`.
    ///
    /// `base` is the integer type the members are stored as, in either byte
    /// order; `values` are the elements by number.  h5py reads the dataset as
    /// integers and finds the members with `h5py.check_enum_dtype`.
    ///
    /// ```no_run
    /// use oxih5::{ByteOrder, Dtype, FileWriter};
    /// let base = Dtype::Int { size: 1, signed: false, order: ByteOrder::Little };
    /// let mut w = FileWriter::new();
    /// w.create_enum_dataset("quality", &base, &[("GOOD", 0), ("BAD", 1)], &[0, 0, 1], &[3])?;
    /// # Ok::<(), oxih5::OxiH5Error>(())
    /// ```
    ///
    /// [`Self::write_dataset_bool`] writes the enumeration that h5py reads as
    /// `bool`.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if `base` is not an integer type, if
    /// `members` is empty, repeats a name or a number, or has a number that
    /// does not fit `base`, if a value is not the number of a member, or for a
    /// wrong number of values or a bad path as in
    /// [`Self::create_dataset_from_values`].
    pub fn create_enum_dataset(
        &mut self,
        path: &str,
        base: &Dtype,
        members: &[(&str, i64)],
        values: &[i64],
        shape: &[usize],
    ) -> Result<&mut Self, OxiH5Error> {
        let what = format!("dataset '{path}'");
        let dtype = Dtype::Enum {
            base: Box::new(base.clone()),
            members: members.iter().map(|&(n, v)| (n.to_string(), v)).collect(),
        };
        let encoded = encode_dtype(&dtype).map_err(|e| about(&what, e))?;
        check_count(&what, &encoded, shape, values.len())?;
        let known: HashSet<i64> = members.iter().map(|&(_, v)| v).collect();
        let mut raw = Vec::with_capacity(values.len() * encoded.elem_size);
        for (index, &value) in values.iter().enumerate() {
            let bytes = enum_value_bytes(base, value)
                .filter(|_| known.contains(&value))
                .ok_or_else(|| {
                    OxiH5Error::Format(format!(
                        "{what}: value[{index}]: the enumeration has no member with value {value}"
                    ))
                })?;
            raw.extend_from_slice(&bytes);
        }
        self.add_value_dataset(path, &dtype, encoded, shape, raw, ValueRefs::default())
    }

    /// Write an attribute of any datatype and shape on a dataset or a group.
    ///
    /// The counterpart of [`Self::create_dataset_from_values`]: one value per
    /// element in row-major order, and an empty `shape` for a scalar.  An
    /// attribute of the same name is replaced.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` for a datatype, values or shape that
    /// [`Self::create_dataset_from_values`] refuses, or if the name is empty or
    /// holds a NUL character, and `OxiH5Error::NotFound` if `path` names no
    /// dataset or group.  Targets of references are checked by [`Self::build`],
    /// which also refuses an attribute too large for an object header message.
    pub fn write_attr_values(
        &mut self,
        path: &str,
        attr_name: &str,
        dtype: &Dtype,
        shape: &[usize],
        values: &[WriteValue],
    ) -> Result<(), OxiH5Error> {
        let what = format!("attribute '{}' of '{path}'", attr_name.escape_debug());
        if attr_name.is_empty() || attr_name.contains('\0') {
            return Err(OxiH5Error::Format(format!(
                "{what}: an attribute name must not be empty or hold a NUL character"
            )));
        }
        let encoded = encode_dtype(dtype).map_err(|e| about(&what, e))?;
        check_count(&what, &encoded, shape, values.len())?;
        let (data, refs) = encode_values(&what, dtype, values)?;
        let kind = AttrKind::Values(EncodedAttr {
            dtype: encoded,
            shape: shape.to_vec(),
            data,
            refs,
        });
        let attrs = attrs_mut(&mut self.root, path)?;
        match attrs.iter_mut().find(|attr| attr.name == attr_name) {
            Some(existing) => existing.kind = kind,
            None => attrs.push(AttrDesc {
                name: attr_name.to_string(),
                kind,
            }),
        }
        Ok(())
    }

    /// Set the fill value of a dataset of any fixed-size datatype.
    ///
    /// The typed `set_fill_value_*` methods cover plain numbers; this one also
    /// covers compounds, arrays, enumerations, fixed-length strings, opaque
    /// values and bitfields.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` if it names a group, if the value does not match
    /// the dataset's datatype, if that datatype holds references or
    /// variable-length values, which have no fill value here, or if the value
    /// is too large for an object header message.
    pub fn set_fill_value(
        &mut self,
        path: &str,
        value: &WriteValue,
    ) -> Result<&mut Self, OxiH5Error> {
        let what = format!("set_fill_value('{path}')");
        let ds = dataset_mut(&mut self.root, path)?;
        let dtype = match ds.datatype_body() {
            Some(body) => parse_datatype(body)?,
            None => {
                let mut body = vec![0u8; ds.elem_type.dt_body_size()];
                write_datatype_body(&mut body, 0, ds.elem_type)?;
                parse_datatype(&body)?
            }
        };
        if encode_dtype(&dtype)?.needs_patches {
            return Err(OxiH5Error::Format(format!(
                "{what}: a datatype with references or variable-length values has no fill \
                 value this writer can store"
            )));
        }
        let (mut bytes, _) = encode_values(&what, &dtype, std::slice::from_ref(value))?;
        if let Some(body) = ds.datatype_body() {
            if let Some(reduced) = StoredNumbers::find(body)? {
                reduced.narrow(&mut bytes)?;
            }
        }
        // The message has 8 bytes before the value and a 16-bit size.
        if pad8(8 + bytes.len()) > usize::from(u16::MAX) {
            return Err(OxiH5Error::Format(format!(
                "{what}: a fill value of {} bytes does not fit an object header message",
                bytes.len()
            )));
        }
        ds.attrs
            .retain(|attr| !matches!(attr.kind, AttrKind::FillValue { .. }));
        ds.attrs.push(AttrDesc {
            name: FILL_VALUE_SENTINEL_NAME.to_string(),
            kind: AttrKind::FillValue { le_bytes: bytes },
        });
        Ok(self)
    }
}
