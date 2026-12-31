//! Numbers that are not stored as processors have them: integers of reduced
//! precision, and floats with parts of unusual size or place.

use crate::float_layout::FloatLayout;
use crate::nbit::{describe, Description, Packing, Params};
use oxih5_core::{Dtype, OxiH5Error};

/// How the numbers of a datatype are stored, where that is not how programs
/// expect them.
///
/// Such bytes are of no use to readers that take an element for an ordinary
/// number; [`StoredNumbers::widen`] makes them that.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredNumbers {
    size: usize,
    form: Form,
}

/// What has to be done to one element.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Form {
    Nothing,
    Integer {
        big_endian: bool,
        signed: bool,
        precision: usize,
        offset: usize,
    },
    Float {
        size: usize,
        big_endian: bool,
        /// `None` when it is not known how to read them.
        layout: Option<FloatLayout>,
        ordinary: FloatLayout,
    },
    Array {
        item: usize,
        base: Box<Form>,
    },
    /// Offset, size and form of the members that have one.
    Compound(Vec<(usize, usize, Form)>),
    /// The elements of a sequence, which are not in the element itself but in
    /// the global heap. They are left to who reads them there.
    Sequence(Box<Form>),
}

impl StoredNumbers {
    /// Look for them in a datatype message; `None` when all are ordinary.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the message is damaged, or places a number
    /// outside its element.
    pub fn find(datatype: &[u8]) -> Result<Option<Self>, OxiH5Error> {
        let (dtype, _) = crate::datatype::parse_datatype_consuming(datatype, 0)?;
        if !contains_numbers(&dtype) {
            return Ok(None);
        }
        // The parser is satisfied with a message without the layout of its number.
        let Ok(description) = describe(datatype) else {
            return Ok(None);
        };
        if !description.is_special() {
            return Ok(None);
        }
        let (size, form) = Form::described(&description, &dtype)?;
        Ok((form != Form::Nothing).then_some(Self { size, form }))
    }

    /// What to do with each element.
    pub(crate) fn form(&self) -> &Form {
        &self.form
    }

    /// Whether some of them are in variable-length sequences. The elements only
    /// refer to those; [`decode_stored_values`](crate::values::decode_stored_values)
    /// reads them.
    pub fn in_sequences(&self) -> bool {
        self.form.has_sequence()
    }

    /// Turn them into ordinary numbers of the same size, in whole elements,
    /// except for those in variable-length sequences.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotImplemented`] when a float has no exact counterpart in
    /// an ordinary one of its size, or a layout that cannot be read.
    pub fn widen(&self, data: &mut [u8]) -> Result<(), OxiH5Error> {
        data.chunks_exact_mut(self.size)
            .try_for_each(|element| self.form.widen(element))
    }

    /// As [`StoredNumbers::widen`]; but when that is not possible, leave the
    /// data as it is and make `dtype`, whose elements it has, an opaque type, so
    /// that nobody takes the bytes for ordinary numbers.
    ///
    /// This is for attributes, which are read all at once: one of them must not
    /// make the others unreadable. Sequences of such numbers are marked as well.
    pub fn widen_or_mark(&self, dtype: &mut Dtype, data: &mut Vec<u8>) {
        let mut wide = data.clone();
        if !self.in_sequences() && self.widen(&mut wide).is_ok() {
            *data = wide;
        } else {
            *dtype = Dtype::Opaque {
                size: self.size,
                tag: format!("{dtype} with numbers in an unusual form"),
            };
        }
    }

    /// The reverse of [`StoredNumbers::widen`]. Unused bits become zero.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the datatype does not have a number.
    pub fn narrow(&self, data: &mut [u8]) -> Result<(), OxiH5Error> {
        data.chunks_exact_mut(self.size)
            .try_for_each(|element| self.form.narrow(element))
    }
}

fn contains_numbers(dtype: &Dtype) -> bool {
    match dtype {
        Dtype::Int { .. } | Dtype::Float { .. } => true,
        Dtype::Array { base, .. } | Dtype::Enum { base, .. } | Dtype::VarLen { base } => {
            contains_numbers(base)
        }
        Dtype::Compound { fields, .. } => fields.iter().any(|f| contains_numbers(&f.dtype)),
        _ => false,
    }
}

/// The value of an element of at most 8 bytes.
fn load(element: &[u8], big_endian: bool) -> u64 {
    let add = |value: u64, &byte: &u8| (value << 8) | u64::from(byte);
    if big_endian {
        element.iter().fold(0, add)
    } else {
        element.iter().rev().fold(0, add)
    }
}

fn store(element: &mut [u8], big_endian: bool, value: u64) {
    let len = element.len();
    if big_endian {
        element.copy_from_slice(&value.to_be_bytes()[8 - len..]);
    } else {
        element.copy_from_slice(&value.to_le_bytes()[..len]);
    }
}

/// Move the bits of a little-endian number of any width down by `n`.
fn shift_down(number: &mut [u8], n: usize) {
    let (bytes, bits) = (n / 8, n % 8);
    for i in 0..number.len() {
        let byte = |at: usize| u16::from(number.get(at).copied().unwrap_or(0));
        number[i] = ((byte(i + bytes) | byte(i + bytes + 1) << 8) >> bits) as u8;
    }
}

/// Move the bits of a little-endian number of any width up by `n`.
fn shift_up(number: &mut [u8], n: usize) {
    let (bytes, bits) = (n / 8, n % 8);
    for i in (0..number.len()).rev() {
        let byte = |below: usize| i.checked_sub(below).map_or(0, |at| u16::from(number[at]));
        number[i] = ((byte(bytes) << 8 | byte(bytes + 1)) << bits >> 8) as u8;
    }
}

/// Give all bits of a little-endian number from `precision` on the same value.
fn fill_from(number: &mut [u8], precision: usize, value: bool) {
    for (i, byte) in number.iter_mut().enumerate().skip(precision / 8) {
        let kept = precision.saturating_sub(i * 8);
        let above = if kept >= 8 { 0 } else { 0xFFu8 << kept };
        *byte = if value { *byte | above } else { *byte & !above };
    }
}

/// Make an ordinary integer of one that has `precision` bits from bit `offset`.
pub(crate) fn widen_integer(
    element: &mut [u8],
    big_endian: bool,
    signed: bool,
    precision: usize,
    offset: usize,
) {
    if big_endian {
        element.reverse();
    }
    shift_down(element, offset);
    let top = precision.saturating_sub(1);
    let negative = element
        .get(top / 8)
        .is_some_and(|b| b >> (top % 8) & 1 == 1);
    fill_from(element, precision, signed && negative);
    if big_endian {
        element.reverse();
    }
}

/// What is left of a [`Description`] while its type is followed.
struct Rest<'a> {
    floats: std::slice::Iter<'a, Option<Option<FloatLayout>>>,
    bases: std::slice::Iter<'a, Description>,
    vax: bool,
}

impl Form {
    /// Size and form of the elements of a type.
    fn described(description: &Description, dtype: &Dtype) -> Result<(usize, Self), OxiH5Error> {
        let packing = Params::new(&description.params).packing(0)?;
        let mut rest = Rest {
            floats: description.floats.iter(),
            bases: description.bases.iter(),
            vax: description.vax,
        };
        Ok((packing.size(), Form::of(&packing, dtype, &mut rest)?))
    }

    fn has_sequence(&self) -> bool {
        match self {
            Form::Sequence(_) => true,
            Form::Array { base, .. } => base.has_sequence(),
            Form::Compound(members) => members.iter().any(|(.., form)| form.has_sequence()),
            _ => false,
        }
    }

    /// The form of the items of an array or sequence.
    pub(crate) fn of_items(&self) -> &Form {
        match self {
            Form::Array { base, .. } | Form::Sequence(base) => base,
            _ => &Form::Nothing,
        }
    }

    /// The form of the member at `offset` of a record.
    pub(crate) fn of_member(&self, offset: usize) -> &Form {
        match self {
            Form::Compound(members) => members
                .iter()
                .find(|(at, ..)| *at == offset)
                .map_or(&Form::Nothing, |(.., form)| form),
            _ => &Form::Nothing,
        }
    }

    fn of(packing: &Packing, dtype: &Dtype, rest: &mut Rest<'_>) -> Result<Self, OxiH5Error> {
        Ok(match (packing, dtype) {
            (
                Packing::Atomic {
                    size,
                    big_endian,
                    precision,
                    offset,
                },
                _,
            ) => match (
                dtype,
                rest.floats.next().copied().flatten(),
                FloatLayout::ieee(*size),
            ) {
                (Dtype::Int { signed, .. }, ..) if *precision < size * 8 => Form::Integer {
                    big_endian: *big_endian,
                    signed: *signed,
                    precision: *precision,
                    offset: *offset,
                },
                // Of other sizes there are no ordinary floats.
                (Dtype::Float { .. }, Some(layout), Some(ordinary))
                    if layout != Some(ordinary) || rest.vax =>
                {
                    Form::Float {
                        size: *size,
                        big_endian: *big_endian,
                        layout: layout.filter(|_| !rest.vax),
                        ordinary,
                    }
                }
                _ => Form::Nothing,
            },
            (Packing::Array { base, .. }, Dtype::Array { base: dtype, .. }) => {
                match Form::of(base, dtype, rest)? {
                    Form::Nothing => Form::Nothing,
                    form => Form::Array {
                        item: base.size(),
                        base: Box::new(form),
                    },
                }
            }
            (Packing::Compound { members, .. }, Dtype::Compound { fields, .. }) => {
                let mut special = Vec::new();
                for ((at, member), field) in members.iter().zip(fields) {
                    let form = Form::of(member, &field.dtype, rest)?;
                    if form != Form::Nothing {
                        special.push((*at, member.size(), form));
                    }
                }
                if special.is_empty() {
                    Form::Nothing
                } else {
                    Form::Compound(special)
                }
            }
            (Packing::Whole { .. }, Dtype::Enum { base, .. } | Dtype::VarLen { base }) => {
                let form = match rest.bases.next() {
                    Some(description) => Form::described(description, base)?.1,
                    None => Form::Nothing,
                };
                match dtype {
                    Dtype::VarLen { .. } if form != Form::Nothing => Form::Sequence(Box::new(form)),
                    _ => form,
                }
            }
            _ => Form::Nothing,
        })
    }

    /// Do something to every part of an element that has a form of its own.
    fn inside(
        &self,
        element: &mut [u8],
        work: impl Fn(&Form, &mut [u8]) -> Result<(), OxiH5Error>,
    ) -> Result<(), OxiH5Error> {
        match self {
            Form::Array { item, base } => element
                .chunks_exact_mut(*item)
                .try_for_each(|item| work(base, item)),
            Form::Compound(members) => {
                members.iter().try_for_each(|(at, size, form)| {
                    match element.get_mut(*at..*at + *size) {
                        Some(member) => work(form, member),
                        None => Ok(()),
                    }
                })
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn widen(&self, element: &mut [u8]) -> Result<(), OxiH5Error> {
        match *self {
            Form::Integer {
                big_endian,
                signed,
                precision,
                offset,
            } => {
                widen_integer(element, big_endian, signed, precision, offset);
                Ok(())
            }
            Form::Float {
                size,
                big_endian,
                layout,
                ordinary,
            } => {
                let bits = load(element, big_endian);
                let layout = layout.ok_or_else(|| {
                    OxiH5Error::NotImplemented(
                        "floats in VAX byte order or a damaged layout".into(),
                    )
                })?;
                let value = layout.convert(bits, &ordinary).ok_or_else(|| {
                    OxiH5Error::NotImplemented(format!(
                        "a float of an unusual layout ({bits:#x}) that has no exact counterpart \
                         in {size} bytes of IEEE 754"
                    ))
                })?;
                store(element, big_endian, value);
                Ok(())
            }
            _ => self.inside(element, Form::widen),
        }
    }

    fn narrow(&self, element: &mut [u8]) -> Result<(), OxiH5Error> {
        match *self {
            Form::Integer {
                big_endian,
                signed,
                precision,
                offset,
            } => {
                let value = element.to_vec();
                widen_integer(element, big_endian, signed, precision, 0);
                if *element != value {
                    return Err(OxiH5Error::Format(
                        "an integer that does not fit the precision of the datatype".into(),
                    ));
                }
                if big_endian {
                    element.reverse();
                }
                fill_from(element, precision, false);
                shift_up(element, offset);
                if big_endian {
                    element.reverse();
                }
                Ok(())
            }
            Form::Float {
                big_endian,
                layout,
                ordinary,
                ..
            } => {
                let bits = load(element, big_endian);
                let stored = layout
                    .and_then(|layout| ordinary.convert(bits, &layout))
                    .ok_or_else(|| {
                        OxiH5Error::Format("a float that the datatype cannot hold exactly".into())
                    })?;
                store(element, big_endian, stored);
                Ok(())
            }
            _ => self.inside(element, Form::narrow),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nbit::tests::{eleven_bits, record};

    #[test]
    fn reduced_integers_become_ordinary_ones() {
        let small = eleven_bits(true);
        let found = StoredNumbers::find(&small)
            .expect("message")
            .expect("reduced");
        let mut data: Vec<u8> = [-5i16, 1023, -1024]
            .iter()
            .flat_map(|v| ((v & 0x7FF) << 3 | 5).to_be_bytes())
            .collect();
        found.widen(&mut data).expect("widen");
        let want: Vec<u8> = [-5i16, 1023, -1024]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        assert_eq!(data, want);

        // In a record, next to a number with all its bits; unsigned.
        let mut unsigned = eleven_bits(false);
        unsigned[1] = 0;
        let whole = [0x10, 8, 0, 0, 2, 0, 0, 0, 0, 0, 16, 0];
        let record = record(5, &[(0, &whole), (3, &unsigned)]);
        let found = StoredNumbers::find(&record)
            .expect("message")
            .expect("reduced");
        let mut data = vec![0xFF, 0x0F, 9, 0xF8, 0x3F];
        found.widen(&mut data).expect("widen");
        assert_eq!(data, [0xFF, 0x0F, 9, 0xFF, 0x07]);

        assert_eq!(StoredNumbers::find(&whole).expect("message"), None);
        let string = [0x13, 0, 0, 0, 5, 0, 0, 0];
        assert_eq!(StoredNumbers::find(&string).expect("message"), None);
        let mut outside = small;
        outside[8] = 9;
        assert!(StoredNumbers::find(&outside).is_err());
    }

    #[test]
    fn integers_of_any_width_are_converted() {
        for (size, precision, offset) in [(24, 100, 8), (24, 129, 63), (3, 20, 2), (1, 1, 7)] {
            for big_endian in [false, true] {
                for (byte, signed) in [(0u8, false), (0, true), (0xFF, true)] {
                    // The lowest bit differs from all others.
                    let mut wide = vec![byte; size];
                    let lowest = if big_endian { size - 1 } else { 0 };
                    wide[lowest] ^= u8::from(precision > 1);
                    let form = Form::Integer {
                        big_endian,
                        signed,
                        precision,
                        offset,
                    };
                    let mut stored = wide.clone();
                    form.narrow(&mut stored).expect("narrow");
                    let ones: u32 = stored.iter().map(|b| b.count_ones()).sum();
                    let low = u32::from(precision > 1);
                    let want = if byte == 0 {
                        low
                    } else {
                        precision as u32 - low
                    };
                    assert_eq!(ones, want, "{size} {precision} {offset}");
                    form.widen(&mut stored).expect("widen");
                    assert_eq!(stored, wide, "{size} {precision} {offset}");
                }
            }
        }
        let form = Form::Integer {
            big_endian: false,
            signed: true,
            precision: 11,
            offset: 3,
        };
        assert!(form.narrow(&mut 1024i16.to_le_bytes()).is_err());
    }
}
