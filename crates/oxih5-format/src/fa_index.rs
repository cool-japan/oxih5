//! Fixed-array chunk index (HDF5 1.10+), used for chunked datasets without an
//! unlimited dimension.
//!
//! The array has one element per chunk that the *maximum* dimensions allow, in
//! row-major order, so an element's position gives the chunk's coordinates.

use crate::btree_v2::{filtered_chunk_size, ChunkRecord};
use crate::ea_index::EaGeometry;
use oxih5_core::OxiH5Error;

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("FA: {what}"))
}

/// `len` bytes at `address`.
fn slice_at(file: &[u8], address: u64, len: u64) -> Result<&[u8], OxiH5Error> {
    usize::try_from(address)
        .ok()
        .zip(usize::try_from(len).ok())
        .and_then(|(a, n)| file.get(a..a.checked_add(n)?))
        .ok_or_else(|| bad(format!("{len} bytes at {address:#x} are outside the file")))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    bytes[at..]
        .iter()
        .take(8)
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// Read the chunk records of the fixed array whose header is at
/// `header_address`. Chunks that do not exist, or that lie outside the current
/// dimensions, are left out.
///
/// ```text
/// header "FAHD":     version 1, client 1 (0 plain, 1 filtered), element size 1,
///                    page bits 1, element count 8, data block address 8, checksum 4
/// data block "FADB": version 1, client 1, header address 8,
///                    [page bitmap], elements, checksum 4
/// ```
///
/// An array of more than `2^page bits` elements has them in pages of that many,
/// each with a checksum, after the data block's own checksum. The bitmap says
/// which pages have been written.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the array is damaged or does not fit the geometry.
pub fn parse_fixed_array(
    file: &[u8],
    header_address: u64,
    geom: &EaGeometry<'_>,
) -> Result<Vec<ChunkRecord>, OxiH5Error> {
    let header = slice_at(file, header_address, 28)?;
    if &header[..4] != b"FAHD" || header[4] != 0 {
        return Err(bad(format!(
            "bad header {:?} at {header_address:#x}",
            &header[..5]
        )));
    }
    let (client, element_size, page_bits) = (header[5], u64::from(header[6]), header[7]);
    let (count, block) = (u64_at(header, 8), u64_at(header, 16));
    if block == u64::MAX {
        return Ok(Vec::new());
    }
    let size_fits = match client {
        0 => element_size == 8,
        1 => (13..=20).contains(&element_size),
        _ => false,
    };
    if !size_fits {
        return Err(bad(format!(
            "elements of {element_size} bytes for client {client}"
        )));
    }
    let grid = ChunkGrid::new(geom)?;
    if count != grid.count {
        return Err(bad(format!(
            "{count} elements for a grid of {} chunks",
            grid.count
        )));
    }

    // With this, no position in the array overflows below. How large the array
    // is does not matter otherwise: what is read of it has to be in the file.
    if count.checked_mul(element_size + 8).is_none() || page_bits > 32 {
        return Err(bad(format!("{count} elements in pages of 2^{page_bits}")));
    }

    let start = slice_at(file, block, 14)?;
    if &start[..4] != b"FADB" || start[4] != 0 || start[5] != client {
        return Err(bad(format!(
            "bad data block {:?} at {block:#x}",
            &start[..6]
        )));
    }
    let mut records = Vec::new();
    let mut read = |first: u64, at: u64, n: u64| -> Result<(), OxiH5Error> {
        let elements = slice_at(file, at, n * element_size)?;
        for (i, element) in (first..).zip(elements.chunks_exact(element_size as usize)) {
            let address = u64_at(element, 0);
            if address == u64::MAX {
                continue;
            }
            let Some(offsets) = grid.offsets(i, geom) else {
                continue;
            };
            let (size, filter_mask) = if client == 0 {
                (geom.chunk_bytes, 0)
            } else {
                filtered_chunk_size(&element[8..]).ok_or_else(|| bad("bad element"))??
            };
            records.push(ChunkRecord {
                address,
                size,
                filter_mask,
                offsets,
            });
        }
        Ok(())
    };

    let body = block.saturating_add(14);
    let page = 1u64 << page_bits;
    if count <= page {
        read(0, body, count)?;
        return Ok(records);
    }
    let pages = count.div_ceil(page);
    let bitmap = slice_at(file, body, pages.div_ceil(8))?;
    let first_page = body.saturating_add(bitmap.len() as u64 + 4);
    let page_len = page * element_size + 4;
    let written = (0..).step_by(8).zip(bitmap).filter(|(_, bits)| **bits != 0);
    for (first_bit, bits) in written {
        for p in (first_bit..pages.min(first_bit + 8)).filter(|p| bits & (0x80 >> (p % 8)) != 0) {
            let first = p * page;
            let at = first_page.saturating_add(p * page_len);
            read(first, at, page.min(count - first))?;
        }
    }
    Ok(records)
}

/// The grid of all chunks a dataset can ever have.
pub(crate) struct ChunkGrid {
    dims: Vec<u64>,
    pub(crate) count: u64,
}

impl ChunkGrid {
    pub(crate) fn new(geom: &EaGeometry<'_>) -> Result<Self, OxiH5Error> {
        let extent = geom.max_dims.unwrap_or(geom.dataset_dims);
        if extent.len() != geom.chunk_dims.len()
            || geom.dataset_dims.len() != extent.len()
            || geom.chunk_dims.contains(&0)
        {
            return Err(bad("the dimensions do not match the chunk's"));
        }
        let dims: Vec<u64> = extent
            .iter()
            .zip(geom.chunk_dims)
            .map(|(e, c)| e.div_ceil(*c))
            .collect();
        let count = dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| bad("the number of chunks overflows"))?;
        Ok(Self { dims, count })
    }

    /// The number of the chunk at these offsets in elements.
    pub(crate) fn index_of(&self, offsets: &[u64], chunk_dims: &[u64]) -> Result<u64, OxiH5Error> {
        let mut index = 0;
        for ((offset, chunk), n) in offsets.iter().zip(chunk_dims).zip(&self.dims) {
            let at = offset / chunk;
            if at >= *n {
                return Err(bad(format!(
                    "the chunk at {offsets:?} is outside the maximum dimensions"
                )));
            }
            // Below `count`, which has been computed without overflow.
            index = index * n + at;
        }
        Ok(index)
    }

    /// Offset in elements of chunk number `i`, if the dataset reaches there now.
    fn offsets(&self, mut i: u64, geom: &EaGeometry<'_>) -> Option<Vec<u64>> {
        let mut offsets = vec![0; self.dims.len()];
        for d in (0..offsets.len()).rev() {
            offsets[d] = (i % self.dims[d]).checked_mul(geom.chunk_dims[d])?;
            i /= self.dims[d];
            if offsets[d] >= geom.dataset_dims[d] {
                return None;
            }
        }
        Some(offsets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GEOM: EaGeometry<'static> = EaGeometry {
        chunk_dims: &[2, 2],
        dataset_dims: &[4, 3],
        max_dims: Some(&[4, 6]),
        chunk_bytes: 16,
    };

    /// An array of six elements in one block, or in pages of `1 << bits`.
    fn array(client: u8, element: impl Fn(u64) -> Vec<u8>, bits: u8, written: u8) -> Vec<u8> {
        let size = element(0).len();
        let mut file = b"FAHD\0".to_vec();
        file.extend([client, size as u8, bits]);
        file.extend(6u64.to_le_bytes());
        file.extend(28u64.to_le_bytes());
        file.extend([0; 4]);
        file.extend(b"FADB\0");
        file.push(client);
        file.extend([0; 8]);
        if 6 <= 1 << bits {
            file.extend((0..6).flat_map(element));
        } else {
            file.push(written);
            file.extend([0; 4]);
            for page in (0..6).collect::<Vec<u64>>().chunks(1 << bits) {
                file.extend(page.iter().flat_map(|&i| element(i)));
                file.extend([0; 4]);
            }
        }
        file.extend([0; 4]);
        file
    }

    fn plain(i: u64) -> Vec<u8> {
        (0x100 * (i + 1)).to_le_bytes().to_vec()
    }

    #[test]
    fn positions_count_in_the_grid_of_the_maximum_dimensions() {
        let file = array(0, plain, 10, 0);
        let got: Vec<(u64, Vec<u64>)> = parse_fixed_array(&file, 0, &GEOM)
            .expect("array")
            .into_iter()
            .map(|r| (r.address, r.offsets))
            .collect();
        // Chunks 2 and 5 are in columns the dataset does not have yet.
        assert_eq!(
            got,
            [
                (0x100, vec![0, 0]),
                (0x200, vec![0, 2]),
                (0x400, vec![2, 0]),
                (0x500, vec![2, 2])
            ]
        );
    }

    #[test]
    fn a_page_that_was_never_written_has_no_chunks() {
        let file = array(0, plain, 1, 0b1010_0000);
        let got = parse_fixed_array(&file, 0, &GEOM).expect("array");
        let got: Vec<u64> = got.iter().map(|r| r.address).collect();
        assert_eq!(got, [0x100, 0x200, 0x500]);
    }

    #[test]
    fn a_filtered_element_has_a_size_of_any_width() {
        for width in [1, 3, 8] {
            let element = |i: u64| {
                let mut e = plain(i);
                e.extend(&(40 + i).to_le_bytes()[..width]);
                e.extend(1u32.to_le_bytes());
                e
            };
            let got = parse_fixed_array(&array(1, element, 10, 0), 0, &GEOM).expect("array");
            assert_eq!((got[3].size, got[3].filter_mask), (44, 1), "{width}");
        }
    }

    #[test]
    fn damaged_arrays_are_errors() {
        let good = array(0, plain, 10, 0);
        for (at, value) in [
            (0, b'X'),
            (6, 9),
            (8, 7),
            (15, 0xFF),
            (17, 0xFF),
            (28, b'X'),
        ] {
            let mut file = good.clone();
            file[at] = value;
            assert!(parse_fixed_array(&file, 0, &GEOM).is_err(), "{at}");
        }
        assert!(parse_fixed_array(&good[..60], 0, &GEOM).is_err());
        assert!(parse_fixed_array(&good, u64::MAX, &GEOM).is_err());
    }

    #[test]
    fn an_array_without_a_data_block_is_empty() {
        let mut file = array(0, plain, 10, 0);
        file[16..24].fill(0xFF);
        assert!(parse_fixed_array(&file, 0, &GEOM)
            .expect("array")
            .is_empty());
    }
}
