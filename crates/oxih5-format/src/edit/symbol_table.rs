//! Adding links to a group that has a symbol table: a version-1 B-tree over
//! nodes of sorted entries, whose names are in a local heap.
//!
//! The root of the tree and the header of the heap keep their addresses, since
//! the group's header, the entry of the group in its parent, and the superblock
//! may all have them.

use super::changes::Changes;
use super::UNDEFINED;
use oxih5_core::OxiH5Error;

const MAX_DEPTH: u32 = 32;
const HEAP_HEADER: usize = 32;
const ENTRY: usize = 40;
/// "No free block" in a local heap.
const NO_BLOCK: u64 = 1;

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("symbol table: {what}"))
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// What a link in a symbol table can be.
#[derive(Debug, Clone, Copy)]
pub(super) enum Value<'v> {
    Hard(u64),
    Soft(&'v str),
}

/// The names of a group, in memory until [`LocalHeap::finish`].
struct LocalHeap {
    address: u64,
    /// Where the data was, and its size there.
    old: (u64, usize),
    data: Vec<u8>,
    free: u64,
}

impl LocalHeap {
    fn open(changes: &Changes<'_>, address: u64) -> Result<Self, OxiH5Error> {
        let header = changes.read(address, HEAP_HEADER)?;
        if &header[..4] != b"HEAP" || header[4] != 0 {
            return Err(bad(format!("bad local heap {:?}", &header[..5])));
        }
        let size = usize::try_from(uint(&header[8..16])).map_err(|_| bad("heap too large"))?;
        let place = uint(&header[24..32]);
        Ok(Self {
            address,
            old: (place, size),
            data: changes.read(place, size)?,
            free: uint(&header[16..24]),
        })
    }

    fn get(&self, at: u64) -> Result<u64, OxiH5Error> {
        usize::try_from(at)
            .ok()
            .and_then(|at| self.data.get(at..at.checked_add(8)?))
            .map(uint)
            .ok_or_else(|| bad("free list outside of the local heap"))
    }

    fn set(&mut self, at: u64, value: u64) -> Result<(), OxiH5Error> {
        let at = at as usize;
        self.data
            .get_mut(at..at + 8)
            .ok_or_else(|| bad("free list outside of the local heap"))?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn name(&self, at: u64) -> Result<&[u8], OxiH5Error> {
        let rest = usize::try_from(at)
            .ok()
            .and_then(|at| self.data.get(at..))
            .ok_or_else(|| bad("name outside of the local heap"))?;
        Ok(rest.split(|&b| b == 0).next().unwrap_or(rest))
    }

    /// Store a string and return its offset.
    fn insert(&mut self, text: &str) -> Result<u64, OxiH5Error> {
        let need = (text.len() as u64 + 1).next_multiple_of(8);
        loop {
            // First block that is large enough. What is left of one must hold
            // the 16 bytes that describe a free block.
            let (mut before, mut at) = (None, self.free);
            let mut last = None;
            for _ in 0..=self.data.len() / 16 {
                if at == NO_BLOCK {
                    break;
                }
                let (next, size) = (self.get(at)?, self.get(at.saturating_add(8))?);
                if size == need || size >= need + 16 {
                    let next = if size == need {
                        next
                    } else {
                        self.set(at + need, next)?;
                        self.set(at + need + 8, size - need)?;
                        at + need
                    };
                    match before {
                        Some(before) => self.set(before, next)?,
                        None => self.free = next,
                    }
                    let start = at as usize;
                    let place = self
                        .data
                        .get_mut(start..start + need as usize)
                        .ok_or_else(|| bad("free block outside of the local heap"))?;
                    place.fill(0);
                    place[..text.len()].copy_from_slice(text.as_bytes());
                    return Ok(at);
                }
                if at.checked_add(size) == Some(self.data.len() as u64) {
                    last = Some(at);
                }
                (before, at) = (Some(at), next);
            }
            if at != NO_BLOCK {
                return Err(bad("the free list of the local heap is a cycle"));
            }
            // Double the heap; its new end is free.
            let old = (self.data.len() as u64).next_multiple_of(8);
            let new = (old * 2).max(old + need + 16);
            self.data.resize(new as usize, 0);
            match last {
                Some(last) => self.set(last + 8, new - last)?,
                None => {
                    self.set(old, self.free)?;
                    self.set(old + 8, new - old)?;
                    self.free = old;
                }
            }
        }
    }

    fn finish(self, changes: &mut Changes<'_>) -> Result<(), OxiH5Error> {
        let (mut place, size) = self.old;
        if self.data.len() == size {
            changes.write(place, &self.data)?;
        } else {
            place = changes.append(&self.data)?;
        }
        let mut header = (self.data.len() as u64).to_le_bytes().to_vec();
        header.extend_from_slice(&self.free.to_le_bytes());
        header.extend_from_slice(&place.to_le_bytes());
        changes.write(self.address + 8, &header)
    }
}

/// A node of the tree. Names in child `i` are after key `i` and not after key
/// `i + 1`; keys are offsets of names in the heap.
struct Node {
    level: u8,
    left: u64,
    right: u64,
    keys: Vec<u64>,
    children: Vec<u64>,
}

struct Table {
    heap: LocalHeap,
    /// Most entries of a symbol table node, and most children of a tree node.
    entries: usize,
    children: usize,
}

/// The new right half of a node that was split, and the key before it.
type Split = Option<(u64, u64)>;

impl Table {
    fn node_size(&self) -> usize {
        24 + self.children * 16 + 8
    }

    fn read(&self, changes: &Changes<'_>, address: u64) -> Result<Node, OxiH5Error> {
        let bytes = changes.read(address, self.node_size())?;
        let count = uint(&bytes[6..8]) as usize;
        if &bytes[..4] != b"TREE" || bytes[4] != 0 || count > self.children {
            return Err(bad(format!("bad node {:?}", &bytes[..8])));
        }
        let word = |i: usize| uint(&bytes[24 + i * 8..32 + i * 8]);
        Ok(Node {
            level: bytes[5],
            left: uint(&bytes[8..16]),
            right: uint(&bytes[16..24]),
            keys: (0..=count).map(|i| word(2 * i)).collect(),
            children: (0..count).map(|i| word(2 * i + 1)).collect(),
        })
    }

    fn write(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        node: &Node,
    ) -> Result<(), OxiH5Error> {
        let mut out = b"TREE\0".to_vec();
        out.push(node.level);
        out.extend_from_slice(&(node.children.len() as u16).to_le_bytes());
        out.extend_from_slice(&node.left.to_le_bytes());
        out.extend_from_slice(&node.right.to_le_bytes());
        for (i, key) in node.keys.iter().enumerate() {
            out.extend_from_slice(&key.to_le_bytes());
            if let Some(child) = node.children.get(i) {
                out.extend_from_slice(&child.to_le_bytes());
            }
        }
        out.resize(self.node_size(), 0);
        changes.write(address, &out)
    }

    fn write_leaf(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        entries: &[Vec<u8>],
    ) -> Result<(), OxiH5Error> {
        let mut out = b"SNOD\x01\0".to_vec();
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend(entries.iter().flatten());
        out.resize(8 + self.entries * ENTRY, 0);
        changes.write(address, &out)
    }

    fn insert_leaf(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        entry: &[u8],
        name: &[u8],
    ) -> Result<Split, OxiH5Error> {
        let bytes = changes.read(address, 8 + self.entries * ENTRY)?;
        let count = uint(&bytes[6..8]) as usize;
        if &bytes[..4] != b"SNOD" || count > self.entries {
            return Err(bad(format!("bad symbol table node {:?}", &bytes[..8])));
        }
        let mut entries: Vec<Vec<u8>> = bytes[8..]
            .chunks_exact(ENTRY)
            .take(count)
            .map(<[u8]>::to_vec)
            .collect();
        let mut at = 0;
        while at < entries.len() && self.heap.name(uint(&entries[at][..8]))? < name {
            at += 1;
        }
        if let Some(next) = entries.get(at) {
            if self.heap.name(uint(&next[..8]))? == name {
                return Err(bad(format!(
                    "'{}' exists already",
                    String::from_utf8_lossy(name)
                )));
            }
        }
        entries.insert(at, entry.to_vec());
        if entries.len() <= self.entries {
            self.write_leaf(changes, address, &entries)?;
            return Ok(None);
        }
        let right = entries.split_off(entries.len() / 2);
        let right_address = changes.allocate(8 + self.entries * ENTRY)?;
        self.write_leaf(changes, address, &entries)?;
        self.write_leaf(changes, right_address, &right)?;
        let last = entries.last().ok_or_else(|| bad("empty node"))?;
        Ok(Some((uint(&last[..8]), right_address)))
    }

    fn insert_below(
        &self,
        changes: &mut Changes<'_>,
        address: u64,
        entry: &[u8],
        name: &[u8],
        depth: u32,
    ) -> Result<Split, OxiH5Error> {
        if depth > MAX_DEPTH {
            return Err(bad("too deep"));
        }
        let mut node = self.read(changes, address)?;
        let offset = uint(&entry[..8]);
        if node.children.is_empty() {
            let leaf = changes.allocate(8 + self.entries * ENTRY)?;
            self.write_leaf(changes, leaf, &[entry.to_vec()])?;
            node.children.push(leaf);
            node.keys = vec![0, offset];
            self.write(changes, address, &node)?;
            return Ok(None);
        }
        // The first child whose last name is not before the new one.
        let count = node.children.len();
        let mut i = 0;
        while i < count && self.heap.name(node.keys[i + 1])? < name {
            i += 1;
        }
        if i == count {
            i -= 1;
            node.keys[count] = offset;
        }
        let split = if node.level == 0 {
            self.insert_leaf(changes, node.children[i], entry, name)?
        } else {
            self.insert_below(changes, node.children[i], entry, name, depth + 1)?
        };
        if let Some((key, right)) = split {
            node.keys.insert(i + 1, key);
            node.children.insert(i + 1, right);
        }
        if node.children.len() <= self.children {
            self.write(changes, address, &node)?;
            return Ok(None);
        }
        let at = node.children.len() / 2;
        let right = Node {
            level: node.level,
            left: address,
            right: node.right,
            keys: node.keys[at..].to_vec(),
            children: node.children.split_off(at),
        };
        node.keys.truncate(at + 1);
        let right_address = changes.allocate(self.node_size())?;
        self.write(changes, right_address, &right)?;
        if right.right != UNDEFINED {
            changes.write(right.right + 8, &right_address.to_le_bytes())?;
        }
        node.right = right_address;
        self.write(changes, address, &node)?;
        Ok(Some((node.keys[at], right_address)))
    }

    fn insert(
        &self,
        changes: &mut Changes<'_>,
        root: u64,
        entry: &[u8],
        name: &[u8],
    ) -> Result<(), OxiH5Error> {
        let Some((key, right)) = self.insert_below(changes, root, entry, name, 0)? else {
            return Ok(());
        };
        // What the root held moves to a new node.
        let left_node = self.read(changes, root)?;
        let left = changes.allocate(self.node_size())?;
        self.write(changes, left, &left_node)?;
        changes.write(right + 8, &left.to_le_bytes())?;
        let last = self.read(changes, right)?.keys.pop();
        let node = Node {
            level: left_node.level + 1,
            left: UNDEFINED,
            right: UNDEFINED,
            keys: vec![
                left_node.keys[0],
                key,
                last.ok_or_else(|| bad("node without keys"))?,
            ],
            children: vec![left, right],
        };
        self.write(changes, root, &node)
    }
}

/// Add links to the symbol table with its tree at `tree` and its local heap at
/// `heap`. `leaf_k` and `internal_k` are the superblock's numbers for groups.
pub(super) fn add<'l>(
    changes: &mut Changes<'_>,
    [tree, heap]: [u64; 2],
    [leaf_k, internal_k]: [u16; 2],
    links: impl Iterator<Item = (&'l str, Value<'l>)>,
) -> Result<(), OxiH5Error> {
    if leaf_k == 0 || internal_k == 0 {
        return Err(bad("nodes without room"));
    }
    let mut table = Table {
        heap: LocalHeap::open(changes, heap)?,
        entries: 2 * usize::from(leaf_k),
        children: 2 * usize::from(internal_k),
    };
    for (name, value) in links {
        let mut entry = table.heap.insert(name)?.to_le_bytes().to_vec();
        match value {
            Value::Hard(address) => {
                entry.extend_from_slice(&address.to_le_bytes());
                entry.resize(ENTRY, 0);
            }
            Value::Soft(path) => {
                let at = u32::try_from(table.heap.insert(path)?)
                    .map_err(|_| bad("local heap too large for a soft link"))?;
                entry.extend_from_slice(&UNDEFINED.to_le_bytes());
                entry.extend_from_slice(&2u32.to_le_bytes());
                entry.extend_from_slice(&[0; 4]);
                entry.extend_from_slice(&at.to_le_bytes());
                entry.resize(ENTRY, 0);
            }
        }
        table.insert(changes, tree, &entry, name.as_bytes())?;
    }
    table.heap.finish(changes)
}
