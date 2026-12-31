//! Inserting chunks into a version-1 B-tree.

use super::changes::Changes;
use super::UNDEFINED;
use crate::btree_v2::ChunkRecord;
use oxih5_core::OxiH5Error;

/// Deeper trees are damaged.
const MAX_DEPTH: u32 = 32;

/// A key: a chunk's stored size, its filter mask and its position in elements,
/// followed by a zero for the bytes of an element. (The key after the last chunk
/// has the element size there.)
#[derive(Debug, Clone, PartialEq)]
struct Key {
    size: u32,
    mask: u32,
    offsets: Vec<u64>,
}

struct Node {
    level: u8,
    left: u64,
    right: u64,
    /// One more than children: child `i` holds what is from key `i` on and
    /// before key `i + 1`.
    keys: Vec<Key>,
    children: Vec<u64>,
}

pub(super) struct ChunkTree<'t> {
    pub(super) chunk_dims: &'t [u64],
    pub(super) elem_size: u64,
    /// Most children of a node.
    pub(super) capacity: usize,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("chunk B-tree: {what}"))
}

impl ChunkTree<'_> {
    fn key_size(&self) -> usize {
        8 + 8 * (self.chunk_dims.len() + 1)
    }

    fn node_size(&self) -> usize {
        24 + (self.capacity + 1) * self.key_size() + self.capacity * 8
    }

    /// The key after every key of the chunk at `offsets`.
    fn end(&self, key: &Key) -> Key {
        let mut offsets: Vec<u64> = key
            .offsets
            .iter()
            .zip(self.chunk_dims)
            .map(|(o, c)| o.saturating_add(*c))
            .collect();
        offsets.push(self.elem_size);
        Key {
            size: 0,
            mask: 0,
            offsets,
        }
    }

    fn is_empty(&self, changes: &Changes<'_>, address: u64) -> Result<bool, OxiH5Error> {
        Ok(changes.read(address, 8)? == b"TREE\x01\x00\x00\x00")
    }

    fn read(&self, changes: &Changes<'_>, address: u64) -> Result<Node, OxiH5Error> {
        let bytes = changes.read(address, self.node_size())?;
        let u64_at = |at: usize| {
            bytes[at..at + 8]
                .iter()
                .rev()
                .fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
        };
        let u32_at = |at: usize| u64_at(at) as u32;
        let count = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        if &bytes[..4] != b"TREE" || bytes[4] != 1 || count == 0 || count > self.capacity {
            return Err(bad(format!(
                "bad node {:?} with {count} entries at {address:#x}",
                &bytes[..6]
            )));
        }
        let step = self.key_size() + 8;
        let key = |i: usize| {
            let at = 24 + i * step;
            Key {
                size: u32_at(at),
                mask: u32_at(at + 4),
                offsets: (at + 8..at + self.key_size())
                    .step_by(8)
                    .map(u64_at)
                    .collect(),
            }
        };
        Ok(Node {
            level: bytes[5],
            left: u64_at(8),
            right: u64_at(16),
            keys: (0..=count).map(key).collect(),
            children: (0..count)
                .map(|i| u64_at(24 + i * step + self.key_size()))
                .collect(),
        })
    }

    fn write(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        node: &Node,
    ) -> Result<(), OxiH5Error> {
        let mut out = Vec::with_capacity(self.node_size());
        out.extend_from_slice(b"TREE");
        out.extend_from_slice(&[1, node.level]);
        out.extend_from_slice(&(node.children.len() as u16).to_le_bytes());
        out.extend_from_slice(&node.left.to_le_bytes());
        out.extend_from_slice(&node.right.to_le_bytes());
        for (i, key) in node.keys.iter().enumerate() {
            out.extend_from_slice(&key.size.to_le_bytes());
            out.extend_from_slice(&key.mask.to_le_bytes());
            for offset in &key.offsets {
                out.extend_from_slice(&offset.to_le_bytes());
            }
            if let Some(child) = node.children.get(i) {
                out.extend_from_slice(&child.to_le_bytes());
            }
        }
        out.resize(self.node_size(), 0);
        changes.write(address, &out)
    }

    /// Insert or replace a chunk; returns the address of the root, which
    /// changes only from undefined.
    pub(super) fn insert(
        &self,
        changes: &mut Changes<'_>,
        root: u64,
        chunk: &ChunkRecord,
    ) -> Result<u64, OxiH5Error> {
        let mut offsets = chunk.offsets.clone();
        offsets.push(0);
        let key = Key {
            size: chunk.size,
            mask: chunk.filter_mask,
            offsets,
        };
        // libhdf5 leaves a root without entries when it removes the last chunk.
        if root == UNDEFINED || self.is_empty(changes, root)? {
            let address = if root == UNDEFINED {
                changes.allocate(self.node_size())?
            } else {
                root
            };
            let end = self.end(&key);
            let node = Node {
                level: 0,
                left: UNDEFINED,
                right: UNDEFINED,
                keys: vec![key, end],
                children: vec![chunk.address],
            };
            self.write(changes, address, &node)?;
            return Ok(address);
        }
        let Some((middle, right)) = self.insert_below(changes, root, &key, chunk.address, 0)?
        else {
            return Ok(root);
        };
        // The root keeps its address: what it held moves to a new node.
        let left_node = self.read(changes, root)?;
        let left = changes.allocate(self.node_size())?;
        self.write(changes, left, &left_node)?;
        let mut right_node = self.read(changes, right)?;
        right_node.left = left;
        self.write(changes, right, &right_node)?;
        let (Some(first), Some(last)) = (left_node.keys.first(), right_node.keys.last()) else {
            return Err(bad("node without keys"));
        };
        let new_root = Node {
            level: left_node.level + 1,
            left: UNDEFINED,
            right: UNDEFINED,
            keys: vec![first.clone(), middle, last.clone()],
            children: vec![left, right],
        };
        self.write(changes, root, &new_root)?;
        Ok(root)
    }

    /// Insert below the node at `address`. A node that overflows is split; the
    /// new right half and the key before it are returned.
    fn insert_below(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        key: &Key,
        child: u64,
        depth: u32,
    ) -> Result<Option<(Key, u64)>, OxiH5Error> {
        if depth > MAX_DEPTH {
            return Err(bad("too deep"));
        }
        let mut node = self.read(changes, address)?;
        let count = node.children.len();
        let before = node.keys[..count]
            .iter()
            .filter(|k| k.offsets <= key.offsets)
            .count();
        let appended = before == count;
        if node.level == 0 {
            match before.checked_sub(1) {
                Some(i) if node.keys[i].offsets == key.offsets => {
                    node.keys[i] = key.clone();
                    node.children[i] = child;
                }
                _ => {
                    node.keys.insert(before, key.clone());
                    node.children.insert(before, child);
                }
            }
        } else {
            let i = before.saturating_sub(1);
            if before == 0 {
                node.keys[0] = key.clone();
            }
            let split = self.insert_below(changes, node.children[i], key, child, depth + 1)?;
            if let Some((middle, right)) = split {
                node.keys.insert(i + 1, middle);
                node.children.insert(i + 1, right);
            }
        }
        if appended {
            let end = self.end(key);
            if let Some(last) = node.keys.last_mut() {
                if last.offsets <= key.offsets {
                    *last = end;
                }
            }
        }
        if node.children.len() <= self.capacity {
            self.write(changes, address, &node)?;
            return Ok(None);
        }

        // Datasets mostly grow at the end, where full nodes save space.
        let len = node.children.len();
        let at = if appended && node.right == UNDEFINED {
            len - (len / 10).max(1)
        } else {
            len / 2
        };
        let right = Node {
            level: node.level,
            left: address,
            right: node.right,
            keys: node.keys[at..].to_vec(),
            children: node.children.split_off(at),
        };
        node.keys.truncate(at + 1);
        let middle = node.keys[at].clone();
        let right_address = changes.allocate(self.node_size())?;
        self.write(changes, right_address, &right)?;
        if right.right != UNDEFINED {
            changes.write(right.right + 8, &right_address.to_le_bytes())?;
        }
        node.right = right_address;
        self.write(changes, address, &node)?;
        Ok(Some((middle, right_address)))
    }
}
