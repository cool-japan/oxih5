//! Reading the records of a version-2 B-tree, whatever they describe.
//!
//! The tree stores fixed-size records in its internal nodes as well as in its
//! leaves. How wide the counts beside a child pointer are is not written
//! anywhere: it follows from how many records fit into a node, so the node size
//! and the record size have to be known to read an internal node.

use std::collections::HashSet;

use crate::superblock::{read_u16_le, read_u32_le, read_u64_le};
use oxih5_core::OxiH5Error;

/// The deepest tree that is followed. Every level multiplies the number of
/// records by at least two, so no real tree comes near.
const MAX_DEPTH: u16 = 32;

/// Signature, version, type and checksum of a node.
const NODE_OVERHEAD: usize = 10;

/// The records of a tree in the tree's order.
#[derive(Debug, Clone)]
pub struct Records<'a> {
    /// What the records describe (the "type" of the tree).
    pub kind: u8,
    /// Bytes per record.
    pub record_size: usize,
    /// Each record's bytes.
    pub records: Vec<&'a [u8]>,
}

/// Bytes needed for any count up to `max`.
fn count_width(max: u64) -> usize {
    (64 - max.leading_zeros() as usize).div_ceil(8).max(1)
}

/// How the nodes at one depth are laid out.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Level {
    /// Records that fit into a node.
    pub(crate) max: u64,
    /// Records a whole subtree of this depth can hold.
    subtree_max: u64,
    /// Bytes of the count of a subtree's records; none are stored for a leaf.
    pub(crate) subtree_width: usize,
}

/// The layout of the nodes of a tree, leaves first, and the width of the count
/// of a child's own records.
pub(crate) fn levels(node_size: usize, record_size: usize, depth: u16) -> (Vec<Level>, usize) {
    let room = node_size.saturating_sub(NODE_OVERHEAD);
    let leaf_max = (room / record_size.max(1)) as u64;
    let count_width = count_width(leaf_max);
    let mut levels = vec![Level {
        max: leaf_max,
        subtree_max: leaf_max,
        subtree_width: 0,
    }];
    for _ in 0..depth {
        let below = levels.last().copied().unwrap_or_default();
        let pointer = 8 + count_width + below.subtree_width;
        let max = (room.saturating_sub(pointer) / (record_size + pointer)) as u64;
        let subtree_max = max
            .saturating_add(1)
            .saturating_mul(below.subtree_max)
            .saturating_add(max);
        levels.push(Level {
            max,
            subtree_max,
            subtree_width: self::count_width(subtree_max),
        });
    }
    (levels, count_width)
}

struct Walk<'a> {
    file: &'a [u8],
    kind: u8,
    record_size: usize,
    /// Bytes of the count of a child's own records.
    count_width: usize,
    levels: Vec<Level>,
    seen: HashSet<u64>,
    records: Vec<&'a [u8]>,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("version 2 B-tree: {what}"))
}

/// Read all records of the tree whose header is at `address`.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the header or a node is damaged, when a node is
/// reached twice, or when a node claims more records than fit into it.
pub fn read_records(file: &[u8], address: u64) -> Result<Records<'_>, OxiH5Error> {
    let base = usize::try_from(address).map_err(|_| bad("header address out of range"))?;
    let header = base
        .checked_add(38)
        .and_then(|end| file.get(base..end))
        .ok_or_else(|| bad(format!("header at {address:#x} is outside the file")))?;
    if &header[..4] != b"BTHD" {
        return Err(bad(format!(
            "bad signature {:?} at {address:#x}",
            &header[..4]
        )));
    }
    if header[4] != 0 {
        return Err(bad(format!("unsupported version {}", header[4])));
    }
    let kind = header[5];
    let node_size = read_u32_le(header, 6)? as usize;
    let record_size = usize::from(read_u16_le(header, 10)?);
    let depth = read_u16_le(header, 12)?;
    let root = read_u64_le(header, 16)?;
    let root_count = read_u16_le(header, 24)?;

    let mut out = Records {
        kind,
        record_size,
        records: Vec::new(),
    };
    if root == u64::MAX || root_count == 0 {
        return Ok(out);
    }
    if depth > MAX_DEPTH {
        return Err(bad(format!("depth {depth} exceeds {MAX_DEPTH}")));
    }
    if record_size == 0 {
        return Err(bad("records of zero bytes"));
    }

    let (levels, count_width) = levels(node_size, record_size, depth);
    let mut walk = Walk {
        file,
        kind,
        record_size,
        count_width,
        levels,
        seen: HashSet::new(),
        records: Vec::new(),
    };
    walk.node(root, usize::from(depth), usize::from(root_count))?;
    out.records = walk.records;
    Ok(out)
}

/// An unsigned little-endian number of up to eight bytes.
fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .take(8)
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

impl<'a> Walk<'a> {
    fn node(&mut self, address: u64, depth: usize, count: usize) -> Result<(), OxiH5Error> {
        if !self.seen.insert(address) {
            return Err(bad(format!("node at {address:#x} is reached twice")));
        }
        let below = depth
            .checked_sub(1)
            .and_then(|d| self.levels.get(d))
            .copied();
        let pointer = below.map_or(0, |l| 8 + self.count_width + l.subtree_width);
        let children = if depth == 0 { 0 } else { count + 1 };

        let file = self.file;
        let base = usize::try_from(address).map_err(|_| bad("node address out of range"))?;
        // Counts are 16 bits and sizes small, so the products cannot overflow.
        let node = base
            .checked_add(6 + count * self.record_size + children * pointer)
            .and_then(|end| file.get(base..end))
            .ok_or_else(|| {
                bad(format!(
                    "node at {address:#x} with {count} records is outside the file"
                ))
            })?;
        let signature: &[u8] = if depth == 0 { b"BTLF" } else { b"BTIN" };
        if &node[..4] != signature || node[4] != 0 || node[5] != self.kind {
            return Err(bad(format!(
                "bad node at {address:#x} (depth {depth}): {:?}",
                &node[..6]
            )));
        }

        let (records, pointers) = node[6..].split_at(count * self.record_size);
        let mut records = records.chunks_exact(self.record_size);
        if depth == 0 {
            self.records.extend(records);
            return Ok(());
        }
        for child in pointers.chunks_exact(pointer) {
            let child_address = uint(&child[..8]);
            let child_count = uint(&child[8..8 + self.count_width]);
            let child_count =
                usize::try_from(child_count).map_err(|_| bad("record count out of range"))?;
            if child_count > usize::from(u16::MAX) {
                return Err(bad(format!("node with {child_count} records")));
            }
            self.node(child_address, depth - 1, child_count)?;
            // The records of a node separate its children.
            self.records.extend(records.next());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_takes_the_bytes_its_maximum_needs() {
        for (max, width) in [(0, 1), (1, 1), (255, 1), (256, 2), (65_535, 2), (65_536, 3)] {
            assert_eq!(count_width(max), width, "{max}");
        }
    }

    /// Records 1, 2 in a leaf, 3 in the root, 4, 5 in a second leaf.
    fn two_level_tree() -> Vec<u8> {
        let mut file = vec![0u8; 0x200];
        let put = |file: &mut Vec<u8>, at: usize, bytes: &[u8]| {
            file[at..at + bytes.len()].copy_from_slice(bytes);
        };
        put(&mut file, 0, b"BTHD\0\x05");
        put(&mut file, 6, &64u32.to_le_bytes());
        put(&mut file, 10, &2u16.to_le_bytes());
        put(&mut file, 12, &1u16.to_le_bytes());
        put(&mut file, 16, &0x100u64.to_le_bytes());
        put(&mut file, 24, &1u16.to_le_bytes());
        put(&mut file, 0x80, b"BTLF\0\x05\x01\0\x02\0");
        put(&mut file, 0xC0, b"BTLF\0\x05\x04\0\x05\0");
        put(&mut file, 0x100, b"BTIN\0\x05\x03\0");
        put(&mut file, 0x108, &0x80u64.to_le_bytes());
        file[0x110] = 2;
        put(&mut file, 0x111, &0xC0u64.to_le_bytes());
        file[0x119] = 2;
        file
    }

    #[test]
    fn internal_nodes_contribute_their_own_records_in_order() {
        let file = two_level_tree();
        let tree = read_records(&file, 0).expect("tree");
        let got: Vec<u8> = tree.records.iter().map(|r| r[0]).collect();
        assert_eq!((tree.kind, tree.record_size), (5, 2));
        assert_eq!(got, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn a_node_reached_twice_is_an_error() {
        let mut file = two_level_tree();
        file[0x111] = 0x80;
        assert!(read_records(&file, 0).is_err());
    }

    #[test]
    fn a_count_beyond_the_file_is_an_error() {
        let mut file = two_level_tree();
        file[0x119] = 255;
        assert!(read_records(&file, 0).is_err());
    }
}
