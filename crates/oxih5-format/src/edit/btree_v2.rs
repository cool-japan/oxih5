//! Inserting records into a version-2 B-tree.

use std::cmp::Ordering;

use super::changes::Changes;
use super::UNDEFINED;
use crate::btree_v2_walk::{levels, Level};
use oxih5_core::OxiH5Error;

/// Deeper trees are damaged.
const MAX_DEPTH: u16 = 32;

/// Larger nodes are not changed. libhdf5 makes nodes of 512 and 2048 bytes; a
/// damaged header can say 4 GiB.
const MAX_NODE: usize = 1 << 24;

/// Bytes of the header at the start of a tree.
const HEADER: usize = 38;

/// The order of two records.
pub(super) type Compare<'c> = &'c dyn Fn(&[u8], &[u8]) -> Ordering;

/// Where a node is, its number of records, and that of its whole subtree.
#[derive(Debug, Clone, Copy)]
struct Child {
    address: u64,
    count: u64,
    total: u64,
}

struct Node {
    records: Vec<Vec<u8>>,
    /// Empty for a leaf, else one more than records.
    children: Vec<Child>,
}

/// A node after an insertion, and what it split off: the record in between and
/// the new node after it.
struct Inserted {
    node: Child,
    split: Option<(Vec<u8>, Child)>,
}

pub(super) struct Tree {
    address: u64,
    kind: u8,
    node_size: usize,
    record_size: usize,
    depth: u16,
    root: Child,
    levels: Vec<Level>,
    count_width: usize,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("version 2 B-tree: {what}"))
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

impl Tree {
    /// Create an empty tree and return it.
    pub(super) fn create(
        changes: &mut Changes<'_>,
        kind: u8,
        node_size: u32,
        record_size: u16,
        split_percent: u8,
        merge_percent: u8,
    ) -> Result<Self, OxiH5Error> {
        let mut header = Vec::with_capacity(HEADER);
        header.extend_from_slice(b"BTHD");
        header.extend_from_slice(&[0, kind]);
        header.extend_from_slice(&node_size.to_le_bytes());
        header.extend_from_slice(&record_size.to_le_bytes());
        header.extend_from_slice(&[0, 0, split_percent, merge_percent]);
        header.extend_from_slice(&UNDEFINED.to_le_bytes());
        header.resize(HEADER, 0);
        let address = changes.append(&header)?;
        changes.seal(address, HEADER);
        Self::open(changes, address)
    }

    /// Open the tree whose header is at `address`.
    pub(super) fn open(changes: &Changes<'_>, address: u64) -> Result<Self, OxiH5Error> {
        let header = changes.read(address, HEADER)?;
        if &header[..4] != b"BTHD" || header[4] != 0 {
            return Err(bad(format!("bad header {:?}", &header[..5])));
        }
        let node_size = uint(&header[6..10]) as usize;
        let record_size = uint(&header[10..12]) as usize;
        let depth = uint(&header[12..14]) as u16;
        if depth > MAX_DEPTH || record_size == 0 {
            return Err(bad(format!(
                "depth {depth}, records of {record_size} bytes"
            )));
        }
        if node_size > MAX_NODE {
            return Err(OxiH5Error::NotImplemented(format!(
                "changing a B-tree with nodes of {node_size} bytes"
            )));
        }
        let (levels, count_width) = levels(node_size, record_size, depth);
        if levels[0].max < 2 {
            return Err(bad(format!(
                "nodes of {node_size} bytes for records of {record_size}"
            )));
        }
        Ok(Self {
            address,
            kind: header[5],
            node_size,
            record_size,
            depth,
            root: Child {
                address: uint(&header[16..24]),
                count: uint(&header[24..26]),
                total: uint(&header[26..34]),
            },
            levels,
            count_width,
        })
    }

    pub(super) fn address(&self) -> u64 {
        self.address
    }

    pub(super) fn kind(&self) -> u8 {
        self.kind
    }

    pub(super) fn record_size(&self) -> usize {
        self.record_size
    }

    fn level(&self, depth: u16) -> Result<Level, OxiH5Error> {
        self.levels
            .get(usize::from(depth))
            .copied()
            .ok_or_else(|| bad("too deep"))
    }

    fn read(&self, changes: &Changes<'_>, at: Child, depth: u16) -> Result<Node, OxiH5Error> {
        let bytes = changes.read(at.address, self.node_size)?;
        let signature: &[u8] = if depth == 0 { b"BTLF" } else { b"BTIN" };
        if &bytes[..4] != signature
            || bytes[4] != 0
            || bytes[5] != self.kind
            || at.count > self.level(depth)?.max
        {
            return Err(bad(format!(
                "bad node {:?} with {} records",
                &bytes[..6],
                at.count
            )));
        }
        let records_end = 6 + at.count as usize * self.record_size;
        let records = bytes[6..records_end]
            .chunks_exact(self.record_size)
            .map(<[u8]>::to_vec)
            .collect();
        let Some(below) = depth.checked_sub(1) else {
            return Ok(Node {
                records,
                children: Vec::new(),
            });
        };
        let total_width = self.level(below)?.subtree_width;
        let step = 8 + self.count_width + total_width;
        let children = bytes[records_end..]
            .chunks_exact(step)
            .take(at.count as usize + 1)
            .map(|c| {
                let count = uint(&c[8..8 + self.count_width]);
                Child {
                    address: uint(&c[..8]),
                    count,
                    total: if below == 0 {
                        count
                    } else {
                        uint(&c[8 + self.count_width..])
                    },
                }
            })
            .collect();
        Ok(Node { records, children })
    }

    /// Write a node and return what its parent has to know.
    fn write(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        node: &Node,
        depth: u16,
    ) -> Result<Child, OxiH5Error> {
        let mut out = Vec::with_capacity(self.node_size);
        out.extend_from_slice(if depth == 0 { b"BTLF" } else { b"BTIN" });
        out.extend_from_slice(&[0, self.kind]);
        for record in &node.records {
            out.extend_from_slice(record);
        }
        if let Some(below) = depth.checked_sub(1) {
            let total_width = self.level(below)?.subtree_width;
            for child in &node.children {
                out.extend_from_slice(&child.address.to_le_bytes());
                out.extend_from_slice(&child.count.to_le_bytes()[..self.count_width]);
                out.extend_from_slice(&child.total.to_le_bytes()[..total_width]);
            }
        }
        // The checksum follows the used part, not the node.
        changes.seal(address, out.len() + 4);
        out.resize(self.node_size, 0);
        changes.write(address, &out)?;
        let count = node.records.len() as u64;
        Ok(Child {
            address,
            count,
            total: count + node.children.iter().map(|c| c.total).sum::<u64>(),
        })
    }

    /// All records that `order` finds equal to what is looked for.
    pub(super) fn matching(
        &self,
        changes: &Changes<'_>,
        order: &dyn Fn(&[u8]) -> Ordering,
    ) -> Result<Vec<Vec<u8>>, OxiH5Error> {
        let mut found = Vec::new();
        if self.root.address != UNDEFINED && self.root.count > 0 {
            self.matching_at(changes, self.root, self.depth, order, &mut found)?;
        }
        Ok(found)
    }

    fn matching_at(
        &self,
        changes: &Changes<'_>,
        at: Child,
        depth: u16,
        order: &dyn Fn(&[u8]) -> Ordering,
        found: &mut Vec<Vec<u8>>,
    ) -> Result<(), OxiH5Error> {
        let node = self.read(changes, at, depth)?;
        let first = node.records.partition_point(|r| order(r).is_lt());
        let end = node.records.partition_point(|r| order(r).is_le());
        for i in first..=end {
            if depth > 0 {
                let child = *node.children.get(i).ok_or_else(|| bad("missing child"))?;
                self.matching_at(changes, child, depth - 1, order, found)?;
            }
            if i < end {
                found.push(node.records[i].clone());
            }
        }
        Ok(())
    }

    /// Insert a record, or replace the one that compares equal.
    pub(super) fn insert(
        &mut self,
        changes: &mut Changes<'_>,
        record: &[u8],
        compare: Compare<'_>,
    ) -> Result<(), OxiH5Error> {
        if record.len() != self.record_size {
            return Err(bad(format!(
                "a record of {} bytes in a tree of {}",
                record.len(),
                self.record_size
            )));
        }
        if self.root.address == UNDEFINED || self.root.count == 0 {
            // An emptied tree has no root node.
            self.depth = 0;
            let address = changes.allocate(self.node_size)?;
            let node = Node {
                records: vec![record.to_vec()],
                children: Vec::new(),
            };
            self.root = self.write(changes, address, &node, 0)?;
        } else {
            let done = self.insert_at(changes, self.root, self.depth, record, compare, true)?;
            self.root = done.node;
            if let Some((middle, right)) = done.split {
                self.depth += 1;
                self.levels = levels(self.node_size, self.record_size, self.depth).0;
                if self.depth > MAX_DEPTH || self.level(self.depth)?.max < 2 {
                    return Err(bad("too deep"));
                }
                let node = Node {
                    records: vec![middle],
                    children: vec![done.node, right],
                };
                let address = changes.allocate(self.node_size)?;
                self.root = self.write(changes, address, &node, self.depth)?;
            }
        }

        let mut tail = Vec::with_capacity(18);
        tail.extend_from_slice(&self.root.address.to_le_bytes());
        tail.extend_from_slice(&(self.root.count as u16).to_le_bytes());
        tail.extend_from_slice(&self.root.total.to_le_bytes());
        changes.write(self.address + 12, &self.depth.to_le_bytes())?;
        changes.write(self.address + 16, &tail)?;
        changes.seal(self.address, HEADER);
        Ok(())
    }

    /// Insert below the node `at`; `last` when nothing in the tree is after it.
    fn insert_at(
        &self,
        changes: &mut Changes<'_>,
        at: Child,
        depth: u16,
        record: &[u8],
        compare: Compare<'_>,
        last: bool,
    ) -> Result<Inserted, OxiH5Error> {
        let mut node = self.read(changes, at, depth)?;
        let i = node
            .records
            .partition_point(|r| compare(r, record) == Ordering::Less);
        let appended = last && i == node.records.len();
        if node
            .records
            .get(i)
            .is_some_and(|r| compare(r, record) == Ordering::Equal)
        {
            node.records[i] = record.to_vec();
        } else if depth == 0 {
            node.records.insert(i, record.to_vec());
        } else {
            let child = *node.children.get(i).ok_or_else(|| bad("missing child"))?;
            let done = self.insert_at(changes, child, depth - 1, record, compare, appended)?;
            node.children[i] = done.node;
            if let Some((middle, right)) = done.split {
                node.records.insert(i, middle);
                node.children.insert(i + 1, right);
            }
        }
        let max = self.level(depth)?.max as usize;
        if node.records.len() <= max {
            let node = self.write(changes, at.address, &node, depth)?;
            return Ok(Inserted { node, split: None });
        }

        // Datasets mostly grow at the end, where full nodes save space.
        let len = node.records.len();
        let middle_at = if appended {
            len - 1 - (len / 10).max(1)
        } else {
            len / 2
        };
        let right = Node {
            records: node.records.split_off(middle_at + 1),
            children: if depth == 0 {
                Vec::new()
            } else {
                node.children.split_off(middle_at + 1)
            },
        };
        let middle = node.records.pop().ok_or_else(|| bad("empty node"))?;
        let right_address = changes.allocate(self.node_size)?;
        let right = self.write(changes, right_address, &right, depth)?;
        let node = self.write(changes, at.address, &node, depth)?;
        Ok(Inserted {
            node,
            split: Some((middle, right)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btree_v2_walk::read_records;

    /// Fill a tree in the given order and read it back.
    fn check(order: impl Iterator<Item = u32>, count: u32) {
        let file = vec![0u8; 64];
        let mut c = Changes::new(&file, 64);
        let mut tree = Tree::create(&mut c, 10, 128, 8, 100, 40).expect("create");
        let record = |i: u32| [i.to_be_bytes(), (!i).to_be_bytes()].concat();
        let compare = |a: &[u8], b: &[u8]| a[..4].cmp(&b[..4]);
        for i in order {
            tree.insert(&mut c, &record(i), &compare).expect("insert");
        }
        // Once more: replaced, not doubled.
        tree.insert(&mut c, &record(0), &compare).expect("insert");
        assert!(tree.depth >= 3, "depth {}", tree.depth);
        assert_eq!(tree.root.total, u64::from(count));
        let done = c.finish().expect("finish");
        let mut all = file;
        all.extend_from_slice(&done.new_blocks());
        let read = read_records(&all, tree.address()).expect("read");
        assert_eq!(read.records.len(), count as usize);
        for (i, r) in read.records.iter().enumerate() {
            assert_eq!(*r, record(i as u32));
        }
    }

    #[test]
    fn records_stay_sorted_whatever_the_order_of_insertion() {
        check(0..2000, 2000);
        check((0..2000).rev(), 2000);
        check((0..2003).map(|i| i * 1000 % 2003), 2003);
    }
}
