//! Integers of reduced precision: a datatype that uses only some of its bits.

use oxih5_core::{ByteOrder, OxiH5Error};

use super::api_datasets::NumericValues;
use super::dtype::EncodedDtype;
use super::tree::dataset_mut;
use super::FileWriter;

/// Bits of an integer type that hold the number.
#[derive(Clone, Copy)]
struct Field {
    /// Bytes of an element.
    size: usize,
    signed: bool,
    precision: u32,
    offset: u32,
}

impl Field {
    /// An element with `value` in it, `None` when the value has more bits than
    /// there are. The other bits are zero.
    fn element(self, value: i128, order: ByteOrder) -> Option<Vec<u8>> {
        let (low, high) = if self.signed {
            let half = 1i128 << (self.precision - 1);
            (-half, half - 1)
        } else {
            (0, (1i128 << self.precision) - 1)
        };
        if value < low || value > high {
            return None;
        }
        let bits = (value as u128 & ((1 << self.precision) - 1)) << self.offset;
        Some(match order {
            ByteOrder::Little => bits.to_le_bytes()[..self.size].to_vec(),
            ByteOrder::Big => bits.to_be_bytes()[16 - self.size..].to_vec(),
        })
    }

    /// The datatype message.
    fn datatype(self, order: ByteOrder) -> Vec<u8> {
        let bits = u8::from(order == ByteOrder::Big) | u8::from(self.signed) << 3;
        // Version 1, class 0; the bits outside the number are zeros.
        let mut body = vec![0x10, bits, 0, 0];
        body.extend((self.size as u32).to_le_bytes());
        body.extend((self.offset as u16).to_le_bytes());
        body.extend((self.precision as u16).to_le_bytes());
        body
    }
}

impl FileWriter {
    /// Add a dataset of integers that use only `precision` of their bits, from
    /// bit `offset` on.
    ///
    /// The values are given, and read back, as ordinary numbers: the datatype
    /// in the file states where they are in each element. This alone saves no
    /// space; with [`set_nbit`](Self::set_nbit), only the bits in use are
    /// stored.
    ///
    /// ```
    /// use oxih5::{ByteOrder, FileWriter, NumericValues};
    ///
    /// // A 12-bit sensor.
    /// let mut w = FileWriter::new();
    /// let samples = NumericValues::U16(&[0, 4095, 17, 2048]);
    /// w.write_dataset_with_precision("adc", samples, ByteOrder::Little, 12, 0, &[4])?;
    /// w.set_nbit("adc")?;
    /// # Ok::<(), oxih5::OxiH5Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `OxiH5Error::Format` as [`Self::write_dataset_numeric`], or if `values`
    /// are floats, if one needs more bits than `precision`, if the bits do not
    /// lie within the type, or if they would fit into a type of half its size,
    /// which libhdf5 (since 1.14.5) takes for a damaged file.
    pub fn write_dataset_with_precision(
        &mut self,
        path: &str,
        values: NumericValues<'_>,
        order: ByteOrder,
        precision: u32,
        offset: u32,
        shape: &[usize],
    ) -> Result<&mut Self, OxiH5Error> {
        let refuse = |what: String| {
            OxiH5Error::Format(format!("write_dataset_with_precision('{path}'): {what}"))
        };
        let (size, signed, wide): (usize, bool, Vec<i128>) = match values {
            NumericValues::I8(v) => (1, true, v.iter().map(|&x| x.into()).collect()),
            NumericValues::I16(v) => (2, true, v.iter().map(|&x| x.into()).collect()),
            NumericValues::I32(v) => (4, true, v.iter().map(|&x| x.into()).collect()),
            NumericValues::I64(v) => (8, true, v.iter().map(|&x| x.into()).collect()),
            NumericValues::U8(v) => (1, false, v.iter().map(|&x| x.into()).collect()),
            NumericValues::U16(v) => (2, false, v.iter().map(|&x| x.into()).collect()),
            NumericValues::U32(v) => (4, false, v.iter().map(|&x| x.into()).collect()),
            NumericValues::U64(v) => (8, false, v.iter().map(|&x| x.into()).collect()),
            NumericValues::F16(_) | NumericValues::F32(_) | NumericValues::F64(_) => {
                return Err(refuse("only integers can have reduced precision".into()))
            }
        };
        let bits = size as u32 * 8;
        let end = precision.saturating_add(offset);
        if precision == 0 || end > bits {
            return Err(refuse(format!(
                "{precision} bits from bit {offset} on do not lie within {bits}"
            )));
        }
        if size > 1 && end * 2 < bits {
            return Err(refuse(format!(
                "{precision} bits from bit {offset} on fit into an integer of {} bits; libhdf5 \
                 refuses to open larger ones",
                bits / 2
            )));
        }
        // One byte has no order, and libhdf5 forgets the sign of such integers
        // when the type says big-endian.
        let order = if size == 1 { ByteOrder::Little } else { order };
        let field = Field {
            size,
            signed,
            precision,
            offset,
        };
        let mut raw = Vec::with_capacity(wide.len() * size);
        for value in wide {
            let element = field.element(value, order);
            raw.extend(
                element
                    .ok_or_else(|| refuse(format!("{value} needs more than {precision} bits")))?,
            );
        }
        self.add_dataset(path, raw, shape, values.num_type().as_elem(order))?;
        dataset_mut(&mut self.root, path)?.dtype = Some(EncodedDtype {
            body: field.datatype(order),
            elem_size: size,
            label: format!("{precision}-bit integer"),
            vlen_width: None,
            needs_patches: false,
        });
        Ok(self)
    }
}
