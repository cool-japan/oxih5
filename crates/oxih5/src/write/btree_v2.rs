//! Version-2 B-tree writer: the indexes of dense links and attributes.
//!
//! The objects of a fractal heap ([`super::fractal_heap`]) are found through
//! trees of fixed-size records. libhdf5 searches a node by bisection, so the
//! records have to be in its order; a tree in another order lists every record
//! and still fails to find some. The caller supplies them sorted.
//!
//! # Shape
//!
//! Records are in internal nodes as well as in leaves: a node's records
//! separate its children. How wide the counts beside a child address are is
//! nowhere in the file. It follows from how many records fit a node, and
//! [`Level`] computes it as libhdf5 does.
//!
//! The tree is built at once: it is as shallow as possible, has as few nodes as
//! possible, and spreads the records evenly over them. That keeps every node
//! but the root at or above the fill at which libhdf5 merges nodes, which its
//! deletion relies on.
//!
//! # On-disk form
//!
//! ```text
//! header "BTHD"                       leaf "BTLF" and internal node "BTIN"
//!   0.. 4  signature                    0.. 4  signature
//!   4      version = 0                  4      version = 0
//!   5      type                         5      type
//!   6..10  node size                    6..    records
//!  10..12  record size                  ..     children (internal node only)
//!  12..14  depth                        ..     metadata checksum
//!  14      split percent = 100
//!  15      merge percent = 40         child
//!  16..24  root node address            8 bytes   address
//!  24..26  records in the root          1-2 bytes records in the node
//!  26..34  records in the tree          0-8 bytes records in the subtree,
//!  34..38  metadata checksum                      unless the child is a leaf
//! ```
//!
//! A node's checksum follows its last used byte and covers what precedes it.

use super::image::Buf;
use oxih5_core::OxiH5Error;

use super::checksum::metadata_checksum;
use super::format::{fill_zero, write_u16_le, write_u32_le, write_u64_le};
use super::narrow;

/// Tree type: huge objects of a fractal heap without filters.
pub(super) const TYPE_HUGE_OBJECTS: u8 = 1;
/// Tree type: links by name.
pub(super) const TYPE_LINK_NAME: u8 = 5;
/// Tree type: links by creation order.
pub(super) const TYPE_LINK_ORDER: u8 = 6;
/// Tree type: attributes by name.
pub(super) const TYPE_ATTRIBUTE_NAME: u8 = 8;
/// Tree type: attributes by creation order.
pub(super) const TYPE_ATTRIBUTE_ORDER: u8 = 9;

/// Size of the "BTHD" header, checksum included.
pub(super) const HEADER_SIZE: usize = 38;

/// Byte offset of the header checksum within the header.
const HEADER_CHECKSUM_OFFSET: usize = 34;

/// Bytes before the first record of a node: signature, version, type.
const NODE_PREFIX: usize = 6;

/// Bytes of the checksum at the end of a node.
const CHECKSUM_SIZE: usize = 4;

/// Node size libhdf5 uses for every index of links, attributes, huge objects.
pub(super) const INDEX_NODE_SIZE: usize = 512;

/// Percentage fill at which libhdf5 splits a node.
const SPLIT_PERCENT: u8 = 100;
/// Percentage fill at which libhdf5 merges nodes.
const MERGE_PERCENT: u8 = 40;

/// Bytes needed for any count up to `max`.
fn count_width(max: u64) -> usize {
    (u64::BITS - max.leading_zeros()).div_ceil(8).max(1) as usize
}

/// What a node of one depth can hold.
#[derive(Debug, Clone, Copy)]
struct Level {
    /// Records in one node.
    node_max: u64,
    /// Records in one node and everything below it.
    subtree_max: u64,
    /// Bytes of a child's subtree count; 0 when the children are leaves.
    subtree_width: usize,
}

/// One node: records `first..first + count` of the tree are in its subtree.
#[derive(Debug)]
struct Node {
    first: usize,
    count: usize,
    /// Indices of the children; empty for a leaf.
    children: Vec<usize>,
}

impl Node {
    /// Records in the node itself.
    fn own_records(&self) -> usize {
        match self.children.len() {
            0 => self.count,
            n => n - 1,
        }
    }
}

/// A tree for a fixed number of records, laid out but not placed.
///
/// Follows [`super::fractal_heap::FractalHeapWriter`]: plan, assign, write.
#[derive(Debug)]
pub(super) struct BTreeV2Writer {
    kind: u8,
    record_size: usize,
    node_size: usize,
    count: usize,
    /// One per depth, leaves first; the last one is the root's.
    levels: Vec<Level>,
    /// All nodes, children before their parent, the root last.
    nodes: Vec<Node>,
    /// Address of the "BTHD" header; 0 until assigned.
    header_addr: usize,
}

impl BTreeV2Writer {
    /// Lay out a tree of `count` records in nodes of `node_size` bytes.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if a node has no room for two records and
    /// the children around them.
    pub(super) fn plan(
        kind: u8,
        record_size: usize,
        count: usize,
        node_size: usize,
    ) -> Result<Self, OxiH5Error> {
        let room = node_size.saturating_sub(NODE_PREFIX + CHECKSUM_SIZE);
        let too_small = || {
            OxiH5Error::Format(format!(
                "internal writer error: B-tree records of {record_size} bytes in nodes of \
                 {node_size} bytes"
            ))
        };
        let leaf_max = room.checked_div(record_size).ok_or_else(too_small)? as u64;
        if leaf_max < 2 {
            return Err(too_small());
        }
        let own_width = count_width(leaf_max);
        let mut levels = vec![Level {
            node_max: leaf_max,
            subtree_max: leaf_max,
            subtree_width: 0,
        }];
        let mut below = levels[0];
        while below.subtree_max < count as u64 {
            let subtree_width = if levels.len() == 1 {
                0
            } else {
                count_width(below.subtree_max)
            };
            let child_size = 8 + own_width + subtree_width;
            let node_max = (room.saturating_sub(child_size) / (record_size + child_size)) as u64;
            if node_max < 2 {
                return Err(too_small());
            }
            below = Level {
                node_max,
                subtree_max: (node_max + 1)
                    .saturating_mul(below.subtree_max)
                    .saturating_add(node_max),
                subtree_width,
            };
            levels.push(below);
        }

        let mut tree = Self {
            kind,
            record_size,
            node_size,
            count,
            levels,
            nodes: Vec::new(),
            header_addr: 0,
        };
        if count > 0 {
            tree.add_node(0, count, tree.levels.len() - 1);
        }
        Ok(tree)
    }

    /// Add the subtree of `count` records from `first` on; returns its index.
    fn add_node(&mut self, first: usize, count: usize, depth: usize) -> usize {
        let mut children = Vec::new();
        if depth > 0 {
            // Every child but the last is followed by a record of this node.
            let child_max = self.levels[depth - 1].subtree_max;
            let n = (count as u64 + 1).div_ceil(child_max + 1).max(2) as usize;
            let (each, larger) = ((count + 1) / n, (count + 1) % n);
            let mut at = first;
            for i in 0..n {
                let records = each + usize::from(i < larger) - 1;
                children.push(self.add_node(at, records, depth - 1));
                at += records + 1;
            }
        }
        self.nodes.push(Node {
            first,
            count,
            children,
        });
        self.nodes.len() - 1
    }

    /// Total bytes the tree occupies: header, then its nodes.
    pub(super) fn bytes(&self) -> usize {
        HEADER_SIZE + self.nodes.len() * self.node_size
    }

    /// Place the tree at `base`, header first.
    pub(super) fn assign(&mut self, base: usize) {
        self.header_addr = base;
    }

    /// Address of the "BTHD" header.
    pub(super) fn header_addr(&self) -> u64 {
        self.header_addr as u64
    }

    fn node_addr(&self, index: usize) -> usize {
        self.header_addr + HEADER_SIZE + index * self.node_size
    }

    /// Emit the tree; returns bytes written.
    ///
    /// `records` are all records, one after the other, in the tree's order.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if `records` is not of the planned length.
    pub(super) fn write(&self, buf: &mut dyn Buf, records: &[u8]) -> Result<usize, OxiH5Error> {
        super::check_size(
            "B-tree records",
            records.len(),
            self.count * self.record_size,
        )?;
        let total = self.bytes();
        fill_zero(buf, self.header_addr, total);
        for index in 0..self.nodes.len() {
            self.write_node(buf, index, records);
        }

        let (root, root_records) = match self.nodes.last() {
            Some(node) => (
                self.node_addr(self.nodes.len() - 1) as u64,
                node.own_records(),
            ),
            None => (u64::MAX, 0),
        };
        let base = self.header_addr;
        buf[base..base + 4].copy_from_slice(b"BTHD");
        buf[base + 5] = self.kind;
        write_u32_le(buf, base + 6, narrow("B-tree node size", self.node_size)?);
        write_u16_le(
            buf,
            base + 10,
            narrow("B-tree record size", self.record_size)?,
        );
        write_u16_le(
            buf,
            base + 12,
            narrow("B-tree depth", self.levels.len() - 1)?,
        );
        buf[base + 14] = SPLIT_PERCENT;
        buf[base + 15] = MERGE_PERCENT;
        write_u64_le(buf, base + 16, root);
        write_u16_le(buf, base + 24, narrow("B-tree root records", root_records)?);
        write_u64_le(buf, base + 26, self.count as u64);
        let checksum = metadata_checksum(&buf[base..base + HEADER_CHECKSUM_OFFSET]);
        write_u32_le(buf, base + HEADER_CHECKSUM_OFFSET, checksum);
        Ok(total)
    }

    fn write_node(&self, buf: &mut dyn Buf, index: usize, records: &[u8]) {
        let node = &self.nodes[index];
        let base = self.node_addr(index);
        let size = self.record_size;
        let leaf = node.children.is_empty();
        buf[base..base + 4].copy_from_slice(if leaf { b"BTLF" } else { b"BTIN" });
        buf[base + 5] = self.kind;
        let mut at = base + NODE_PREFIX;
        if leaf {
            let bytes = &records[node.first * size..(node.first + node.count) * size];
            buf[at..at + bytes.len()].copy_from_slice(bytes);
            at += bytes.len();
        } else {
            for &child in &node.children[..node.children.len() - 1] {
                let child = &self.nodes[child];
                let separator = child.first + child.count;
                buf[at..at + size]
                    .copy_from_slice(&records[separator * size..(separator + 1) * size]);
                at += size;
            }
            let own_width = count_width(self.levels[0].node_max);
            let subtree_width = self.subtree_width(node);
            for &child in &node.children {
                write_u64_le(buf, at, self.node_addr(child) as u64);
                at += 8;
                let child = &self.nodes[child];
                for (value, width) in [
                    (child.own_records(), own_width),
                    (child.count, subtree_width),
                ] {
                    buf[at..at + width].copy_from_slice(&(value as u64).to_le_bytes()[..width]);
                    at += width;
                }
            }
        }
        let checksum = metadata_checksum(&buf[base..at]);
        write_u32_le(buf, at, checksum);
    }

    /// Bytes of the subtree counts in an internal node.
    fn subtree_width(&self, node: &Node) -> usize {
        // All leaves are at one depth, so the way down the first child tells it.
        let mut depth = 0;
        let mut node = node;
        while let Some(&child) = node.children.first() {
            depth += 1;
            node = &self.nodes[child];
        }
        self.levels[depth].subtree_width
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxih5_format::btree_v2_walk::read_records;

    /// The record sizes of types 5, 6, 8, 9 and 1.
    const KINDS: [(u8, usize); 5] = [
        (TYPE_LINK_NAME, 11),
        (TYPE_LINK_ORDER, 15),
        (TYPE_ATTRIBUTE_NAME, 17),
        (TYPE_ATTRIBUTE_ORDER, 13),
        (TYPE_HUGE_OBJECTS, 24),
    ];

    fn records(count: usize, size: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|i| {
                let mut record = vec![0u8; size];
                record[..8].copy_from_slice(&(i as u64).to_le_bytes());
                record
            })
            .collect()
    }

    fn written(kind: u8, size: usize, count: usize) -> (BTreeV2Writer, Vec<u8>) {
        let mut tree = BTreeV2Writer::plan(kind, size, count, INDEX_NODE_SIZE).expect("plan");
        tree.assign(0x40);
        let mut buf = vec![0xAAu8; 0x40 + tree.bytes()];
        let wrote = tree.write(&mut buf, &records(count, size)).expect("write");
        assert_eq!(wrote, tree.bytes());
        (tree, buf)
    }

    #[test]
    fn trees_of_every_depth_round_trip_through_the_reader() {
        for (kind, size) in KINDS {
            for count in [0, 1, 2, 20, 45, 46, 47, 500, 5000, 40_000] {
                let (_, buf) = written(kind, size, count);
                let got = read_records(&buf, 0x40).expect("read");
                assert_eq!((got.kind, got.records.len()), (kind, count));
                let want = records(count, size);
                assert!(got.records.iter().copied().eq(want.chunks_exact(size)));
            }
        }
    }

    /// libhdf5's deletion merges a node when its count reaches the merge limit,
    /// so none may start below it; and none may be over-full.
    #[test]
    fn every_node_but_the_root_is_between_the_merge_limit_and_full() {
        fn check(tree: &BTreeV2Writer, index: usize, depth: usize, root: bool) {
            let node = &tree.nodes[index];
            let max = tree.levels[depth].node_max as usize;
            let own = node.own_records();
            let min = if root { 1 } else { max * 40 / 100 };
            assert!(
                (min..=max).contains(&own),
                "{} records of {} bytes: node of depth {depth} with {own} of {max}",
                tree.count,
                tree.record_size
            );
            assert_eq!(node.children.is_empty(), depth == 0);
            for &child in &node.children {
                check(tree, child, depth - 1, false);
            }
        }
        for (kind, size) in KINDS {
            let counts = (1..3000).chain((3000..200_000).step_by(997));
            for count in counts {
                let tree = BTreeV2Writer::plan(kind, size, count, INDEX_NODE_SIZE).expect("plan");
                check(&tree, tree.nodes.len() - 1, tree.levels.len() - 1, true);
            }
        }
    }

    /// What libhdf5 2.0.0 wrote for a link name index: 45 records fill a leaf,
    /// and a tree of 5000 has depth 2, of 40000 depth 3.
    #[test]
    fn the_depth_is_the_one_libhdf5_reaches() {
        for (count, depth) in [
            (45, 0),
            (46, 1),
            (100, 1),
            (1000, 1),
            (5000, 2),
            (40_000, 3),
        ] {
            let (_, buf) = written(TYPE_LINK_NAME, 11, count);
            assert_eq!(u16::from_le_bytes([buf[0x4c], buf[0x4d]]), depth, "{count}");
        }
    }

    #[test]
    fn header_geometry_and_checksums_match_libhdf5() {
        let (_, buf) = written(TYPE_LINK_NAME, 11, 3);
        assert_eq!(&buf[0x40..0x46], b"BTHD\0\x05");
        assert_eq!(buf[0x46..0x4a], 512u32.to_le_bytes());
        assert_eq!(buf[0x4a..0x50], [11, 0, 0, 0, SPLIT_PERCENT, MERGE_PERCENT]);
        assert_eq!(buf[0x58..0x5a], 3u16.to_le_bytes(), "records in the root");
        assert_eq!(buf[0x5a..0x62], 3u64.to_le_bytes(), "records in the tree");
        let checksum = |range: std::ops::Range<usize>| metadata_checksum(&buf[range]).to_le_bytes();
        assert_eq!(buf[0x62..0x66], checksum(0x40..0x62));
        let end = 0x66 + NODE_PREFIX + 33;
        assert_eq!(buf[end..end + 4], checksum(0x66..end));
        assert!(buf[end + 4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn records_that_differ_from_the_plan_are_refused() {
        let tree = BTreeV2Writer::plan(TYPE_LINK_NAME, 11, 3, INDEX_NODE_SIZE).expect("plan");
        let mut buf = vec![0u8; tree.bytes()];
        assert!(tree.write(&mut buf, &[0; 22]).is_err());
        assert!(BTreeV2Writer::plan(TYPE_LINK_NAME, 400, 3, INDEX_NODE_SIZE).is_err());
        assert!(BTreeV2Writer::plan(TYPE_LINK_NAME, 0, 3, INDEX_NODE_SIZE).is_err());
    }
}
