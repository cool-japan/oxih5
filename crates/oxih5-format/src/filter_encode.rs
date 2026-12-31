//! Running a chunk through the filters that an existing dataset declares.

use crate::{filters, nbit, scaleoffset};
use oxih5_core::{FilterPipeline, OxiH5Error};

/// Encode one chunk with the filters of `pipeline`, first to last.
///
/// Returns the chunk and its filter mask, which has a bit for each filter that
/// was skipped. Only szip is, when it would enlarge the chunk, as in libhdf5.
///
/// # Errors
///
/// [`OxiH5Error::NotImplemented`] for a filter this crate cannot apply, whether
/// or not the dataset marks it as optional: a chunk that skips a filter would
/// be correct, but larger than the dataset's creator asked for.
pub fn encode_chunk(data: &[u8], pipeline: &FilterPipeline) -> Result<(Vec<u8>, u32), OxiH5Error> {
    let mut chunk = data.to_vec();
    #[cfg_attr(not(feature = "szip"), allow(unused_mut))]
    let mut skipped = 0;
    for (position, filter) in pipeline.filters.iter().enumerate() {
        let params = &filter.client_data;
        let missing = || OxiH5Error::Format(format!("filter {} without its parameters", filter.id));
        chunk = match filter.id {
            1 => {
                let level = params.first().copied().unwrap_or(6).min(9);
                filters::deflate_compress(&chunk, level as u8)?
            }
            2 => {
                let size = *params.first().ok_or_else(missing)?;
                filters::shuffle(&chunk, size as usize)?
            }
            3 => filters::append_fletcher32(&chunk),
            #[cfg(feature = "szip")]
            4 => match crate::szip::encode(&chunk, params)? {
                Some(coded) => coded,
                None => {
                    skipped |= u32::try_from(position)
                        .ok()
                        .and_then(|n| 1u32.checked_shl(n))
                        .ok_or_else(|| OxiH5Error::Format("more than 32 filters".into()))?;
                    continue;
                }
            },
            #[cfg(not(feature = "szip"))]
            4 => {
                let _ = position;
                return Err(OxiH5Error::UnsupportedFilter(
                    "szip needs the `szip` Cargo feature".into(),
                ));
            }
            5 => nbit::encode(&chunk, params)?,
            6 => scaleoffset::encode(&chunk, params)?,
            id => {
                return Err(OxiH5Error::NotImplemented(format!(
                    "writing chunks with filter {id}{}",
                    filter
                        .name
                        .as_ref()
                        .map_or(String::new(), |n| format!(" ({n})"))
                )))
            }
        };
    }
    Ok((chunk, skipped))
}
