//! Version-2 B-tree indexes of links and chunks.
//!
//! [`crate::btree_v2_walk`] reads the tree; this module gives its records their
//! meaning.

use crate::btree_v2_walk::read_records;
use oxih5_core::OxiH5Error;

/// Parse a group's link name index (type 5), returning the raw heap IDs of all
/// links, or with a `hash` of those whose names have it.
///
/// Each record is a 4-byte name hash ([`crate::checksum::link_name_hash`]) and
/// `heap_id_len` bytes of heap ID.
pub fn parse_name_index(
    file_data: &[u8],
    header_address: u64,
    heap_id_len: u8,
    hash: Option<u32>,
) -> Result<Vec<Vec<u8>>, OxiH5Error> {
    let tree = read_records(file_data, header_address)?;
    let expected = 4 + usize::from(heap_id_len);
    if tree.kind != 5 || tree.record_size != expected {
        return Err(OxiH5Error::Format(format!(
            "link name index: records of type {} and {} bytes, expected type 5 and {expected} bytes",
            tree.kind, tree.record_size
        )));
    }
    Ok(tree
        .records
        .iter()
        .filter(|r| hash.map_or(true, |h| r.starts_with(&h.to_le_bytes())))
        .map(|r| r[4..].to_vec())
        .collect())
}

/// A located chunk in a chunked dataset.
#[derive(Debug, Clone)]
pub struct ChunkRecord {
    /// Byte offset of this chunk's data within the file.
    pub address: u64,
    /// Compressed (or raw) size of this chunk's data in bytes.
    pub size: u32,
    /// Bitmask of disabled filters (0 = all filters active).
    pub filter_mask: u32,
    /// N-dimensional chunk offset in element units.
    pub offsets: Vec<u64>,
}

/// B-tree v2 (HDF5 1.10+) chunk index.
pub struct BTreeV2 {
    records: Vec<ChunkRecord>,
}

impl BTreeV2 {
    /// Parse a B-tree v2 chunk index rooted at `header_address`.
    ///
    /// `ndims` is the number of dataset dimensions.
    pub fn parse(
        file_data: &[u8],
        header_address: u64,
        ndims: usize,
        geom: &ChunkGeometry<'_>,
    ) -> Result<Self, OxiH5Error> {
        let tree = read_records(file_data, header_address)?;
        if tree.kind != 10 && tree.kind != 11 {
            return Err(OxiH5Error::Format(format!(
                "chunk index: B-tree of type {} (expected 10 or 11)",
                tree.kind
            )));
        }
        let records = tree
            .records
            .iter()
            .map(|r| parse_chunk_record(r, tree.kind, ndims, geom))
            .collect::<Result<_, _>>()?;
        Ok(Self { records })
    }

    /// Return all chunk records collected from this tree.
    pub fn records(&self) -> &[ChunkRecord] {
        &self.records
    }
}

/// Chunk geometry needed to turn a version-2 B-tree record into a
/// [`ChunkRecord`].
///
/// A v2 B-tree chunk record stores each chunk's position as a *scaled*
/// coordinate — its index in the chunk grid, not its element offset — and an
/// unfiltered record does not store the chunk's size at all, because every
/// chunk of an unfiltered dataset is the same size.  Both therefore have to be
/// reconstructed from the dataset's chunk shape.
#[derive(Debug, Clone, Copy)]
pub struct ChunkGeometry<'a> {
    /// Per-dimension chunk extent in elements.
    pub chunk_dims: &'a [u64],
    /// Uncompressed size of one whole chunk, in bytes.
    pub chunk_bytes: u32,
}

/// Parse a single chunk record.
///
/// ```text
/// type 10 (unfiltered):  address (8) + scaled[ndims] (8 each)
/// type 11 (filtered):    address (8) + chunk size (1 to 8) + filter mask (4)
///                        + scaled[ndims] (8 each)
/// ```
///
/// The chunk size takes as many bytes as the size of an uncompressed chunk
/// calls for, which is whatever the record has left. An unfiltered record needs
/// no size: every chunk occupies one uncompressed chunk's worth of bytes.
fn parse_chunk_record(
    rec: &[u8],
    btree_type: u8,
    ndims: usize,
    geom: &ChunkGeometry<'_>,
) -> Result<ChunkRecord, OxiH5Error> {
    let bad = || {
        OxiH5Error::Format(format!(
            "chunk record: {} bytes for type {btree_type} with {ndims} dimensions",
            rec.len()
        ))
    };
    let scaled_start = ndims
        .checked_mul(8)
        .and_then(|n| rec.len().checked_sub(n))
        .ok_or_else(bad)?;
    let (prefix, scaled) = rec.split_at(scaled_start);
    let (address, rest) = prefix.split_first_chunk::<8>().ok_or_else(bad)?;
    let (size, filter_mask) = if btree_type == 11 {
        filtered_chunk_size(rest).ok_or_else(bad)??
    } else if rest.is_empty() {
        (geom.chunk_bytes, 0)
    } else {
        return Err(bad());
    };

    // Scale the chunk-grid coordinates up to element offsets, which is what the
    // chunk assembler works in.
    let offsets = scaled
        .chunks_exact(8)
        .enumerate()
        .map(|(d, c)| {
            let coordinate = c
                .iter()
                .rev()
                .fold(0u64, |acc, &b| (acc << 8) | u64::from(b));
            coordinate.saturating_mul(geom.chunk_dims.get(d).copied().unwrap_or(1))
        })
        .collect();
    Ok(ChunkRecord {
        address: u64::from_le_bytes(*address),
        size,
        filter_mask,
        offsets,
    })
}

/// Split `size (1 to 8 bytes) + filter mask (4 bytes)`, as the elements of every
/// filtered chunk index have it. `None` when the length does not fit.
pub(crate) fn filtered_chunk_size(bytes: &[u8]) -> Option<Result<(u32, u32), OxiH5Error>> {
    let (size, mask) = bytes.split_last_chunk::<4>()?;
    if size.is_empty() || size.len() > 8 {
        return None;
    }
    let size = size
        .iter()
        .rev()
        .fold(0u64, |acc, &b| (acc << 8) | u64::from(b));
    Some(
        u32::try_from(size)
            .map(|size| (size, u32::from_le_bytes(*mask)))
            .map_err(|_| OxiH5Error::Format(format!("chunk of {size} bytes exceeds 4 GiB"))),
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal single-leaf B-tree v2 in memory and verify we can
    /// parse the one chunk record it contains.
    #[test]
    fn test_btree_v2_single_leaf() {
        // One 1-D chunk at file offset 0x1000, size 256, filter_mask 0, offset 0.
        // record_size = 8 (addr) + 4 (size) + 4 (filter_mask) + 8 (offset) = 24 bytes
        // type = 11 (filtered)

        let record_size: u16 = 24;
        let ndims: usize = 1;

        // Build the header at position 0.
        let mut buf = vec![0u8; 512];
        let hdr = 0usize;
        buf[hdr..hdr + 4].copy_from_slice(b"BTHD");
        buf[hdr + 4] = 0; // version
        buf[hdr + 5] = 11; // type = filtered chunk
        buf[hdr + 6..hdr + 10].copy_from_slice(&100u32.to_le_bytes()); // node_size (dummy)
        buf[hdr + 10..hdr + 12].copy_from_slice(&record_size.to_le_bytes());
        buf[hdr + 12..hdr + 14].copy_from_slice(&0u16.to_le_bytes()); // depth = 0 (leaf)
        buf[hdr + 14] = 75; // split percent
        buf[hdr + 15] = 25; // merge percent
                            // root_addr at hdr+16: point to position 64 (leaf node)
        let leaf_pos: u64 = 64;
        buf[hdr + 16..hdr + 24].copy_from_slice(&leaf_pos.to_le_bytes());
        buf[hdr + 24..hdr + 26].copy_from_slice(&1u16.to_le_bytes()); // 1 record in root
                                                                      // total_records at hdr+26 (8 bytes)
        buf[hdr + 26..hdr + 34].copy_from_slice(&1u64.to_le_bytes());
        // checksum at hdr+34 (4 bytes) — ignored in parsing
        buf[hdr + 34..hdr + 38].copy_from_slice(&0u32.to_le_bytes());

        // Build the leaf node at position 64.
        let leaf = leaf_pos as usize;
        buf[leaf..leaf + 4].copy_from_slice(b"BTLF");
        buf[leaf + 4] = 0; // version
        buf[leaf + 5] = 11; // type
                            // Record at leaf+6:
        let r = leaf + 6;
        let chunk_addr: u64 = 0x1000;
        buf[r..r + 8].copy_from_slice(&chunk_addr.to_le_bytes()); // address
        buf[r + 8..r + 12].copy_from_slice(&256u32.to_le_bytes()); // size
        buf[r + 12..r + 16].copy_from_slice(&0u32.to_le_bytes()); // filter_mask
        buf[r + 16..r + 24].copy_from_slice(&0u64.to_le_bytes()); // offset[0] = 0
                                                                  // checksum after records (not validated, just needs to be present)
        buf[r + 24..r + 28].copy_from_slice(&0u32.to_le_bytes());

        let geom = ChunkGeometry {
            chunk_dims: &[1],
            chunk_bytes: 0,
        };
        let tree = BTreeV2::parse(&buf, 0, ndims, &geom).expect("parse failed");
        assert_eq!(tree.records().len(), 1);
        let rec = &tree.records()[0];
        assert_eq!(rec.address, 0x1000);
        assert_eq!(rec.size, 256);
        assert_eq!(rec.filter_mask, 0);
        assert_eq!(rec.offsets, vec![0u64]);
    }

    #[test]
    fn test_btree_v2_empty_undefined_root() {
        // A header pointing to UNDEF root should yield zero records.
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"BTHD");
        buf[4] = 0; // version
        buf[5] = 10; // type = non-filtered
        buf[6..10].copy_from_slice(&64u32.to_le_bytes()); // node_size
        buf[10..12].copy_from_slice(&24u16.to_le_bytes()); // record_size
        buf[12..14].copy_from_slice(&0u16.to_le_bytes()); // depth
        buf[14] = 75;
        buf[15] = 25;
        // root_addr = UNDEF
        buf[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        buf[24..26].copy_from_slice(&0u16.to_le_bytes());
        buf[26..34].copy_from_slice(&0u64.to_le_bytes());
        buf[34..38].copy_from_slice(&0u32.to_le_bytes());

        let geom = ChunkGeometry {
            chunk_dims: &[1],
            chunk_bytes: 0,
        };
        let tree = BTreeV2::parse(&buf, 0, 1, &geom).expect("parse failed");
        assert!(tree.records().is_empty());
    }

    #[test]
    fn test_bad_signature_rejected() {
        let buf = vec![0u8; 64];
        // Starts with all zeros — "BTHD" not present.
        let geom = ChunkGeometry {
            chunk_dims: &[1],
            chunk_bytes: 0,
        };
        let result = BTreeV2::parse(&buf, 0, 1, &geom);
        assert!(result.is_err());
    }

    /// Build a minimal BTHD+BTLF with 2 type-5 records (heap_id_len=8:
    /// 4-byte hash + 8-byte heap_id) and verify parse_name_index returns
    /// both heap IDs with correct bytes.
    #[test]
    fn test_btree_v2_name_index_single_leaf() {
        // type 5, heap_id_len = 8 → record_size = 4 + 8 = 12 bytes
        let heap_id_len: u8 = 8;
        let record_size: u16 = 12; // 4 hash + 8 id

        // Leaf node position in the buffer.
        let leaf_pos: u64 = 64;

        let mut buf = vec![0u8; 256];

        // ----- BTHD header at offset 0 -----
        buf[0..4].copy_from_slice(b"BTHD");
        buf[4] = 0; // version
        buf[5] = 5; // type = group name index
        buf[6..10].copy_from_slice(&128u32.to_le_bytes()); // node_size (dummy)
        buf[10..12].copy_from_slice(&record_size.to_le_bytes()); // record_size = 12
        buf[12..14].copy_from_slice(&0u16.to_le_bytes()); // depth = 0 (leaf)
        buf[14] = 75; // split percent
        buf[15] = 25; // merge percent
        buf[16..24].copy_from_slice(&leaf_pos.to_le_bytes()); // root_addr
        buf[24..26].copy_from_slice(&2u16.to_le_bytes()); // 2 records in root
        buf[26..34].copy_from_slice(&2u64.to_le_bytes()); // total records
        buf[34..38].copy_from_slice(&0u32.to_le_bytes()); // checksum (ignored)

        // ----- BTLF leaf at offset 64 -----
        let leaf = leaf_pos as usize;
        buf[leaf..leaf + 4].copy_from_slice(b"BTLF");
        buf[leaf + 4] = 0; // version
        buf[leaf + 5] = 5; // type

        // Record 0: 4-byte hash + 8-byte heap_id
        let r0 = leaf + 6;
        buf[r0..r0 + 4].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes()); // hash (ignored)
        let id0: [u8; 8] = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        buf[r0 + 4..r0 + 12].copy_from_slice(&id0);

        // Record 1: 4-byte hash + 8-byte heap_id
        let r1 = r0 + 12;
        buf[r1..r1 + 4].copy_from_slice(&0xCAFE_BABE_u32.to_le_bytes()); // hash (ignored)
        let id1: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        buf[r1 + 4..r1 + 12].copy_from_slice(&id1);

        let ids = parse_name_index(&buf, 0, heap_id_len, None).expect("parse_name_index failed");
        assert_eq!(ids.len(), 2, "expected 2 heap IDs, got {}", ids.len());
        assert_eq!(ids[0], id0.to_vec(), "first heap_id mismatch");
        assert_eq!(ids[1], id1.to_vec(), "second heap_id mismatch");
    }
}
