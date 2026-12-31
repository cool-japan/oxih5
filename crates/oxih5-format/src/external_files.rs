//! The External Data Files message (0x0007): a contiguous dataset whose values
//! are in other files, without any HDF5 structure there.

use crate::superblock::{read_u16_le, read_u64_le};
use oxih5_core::OxiH5Error;

/// One piece of a dataset's data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalFile {
    /// Path of the file, as the dataset's creator gave it.
    pub name: String,
    /// Where the data starts in it.
    pub offset: u64,
    /// Length of the data, `u64::MAX` for as much as the dataset needs.
    pub size: u64,
}

/// Parse an External Data Files message.
///
/// ```text
/// version 1 (= 1), reserved 3, allocated slots 2, used slots 2, local heap 8
/// per slot: name's offset in the heap 8, offset in the file 8, size 8
/// ```
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the message or the heap with the names is damaged.
pub fn parse_external_files(file: &[u8], body: &[u8]) -> Result<Vec<ExternalFile>, OxiH5Error> {
    if body.first() != Some(&1) {
        return Err(OxiH5Error::Format(format!(
            "external data files: message of version {:?}",
            body.first()
        )));
    }
    let used = usize::from(read_u16_le(body, 6)?);
    let heap = crate::heap::parse(file, read_u64_le(body, 8)?)?;
    (0..used)
        .map(|slot| {
            let at = 16 + slot * 24;
            let name = usize::try_from(read_u64_le(body, at)?)
                .map_err(|_| OxiH5Error::Format("external data files: bad name".into()))?;
            Ok(ExternalFile {
                name: heap.name_at(name)?.to_string(),
                offset: read_u64_le(body, at + 8)?,
                size: read_u64_le(body, at + 16)?,
            })
        })
        .collect()
}
