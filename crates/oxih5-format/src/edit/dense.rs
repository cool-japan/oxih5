//! Adding to dense storage: a fractal heap of messages, indexed by name and
//! possibly by creation order.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;

use super::btree_v2::Tree;
use super::changes::Changes;
use super::fractal_heap::{Heap, HeapKind};
use super::UNDEFINED;
use crate::btree_v2_walk::read_records;
use crate::checksum::link_name_hash;
use crate::fractal_heap::FractalHeap;
use oxih5_core::OxiH5Error;

/// Links or attributes: how the index records are laid out.
#[derive(Debug, Clone, Copy)]
pub(super) struct DenseKind {
    pub(super) heap: HeapKind,
    /// Types of the indexes by name and by order.
    pub(super) trees: [u8; 2],
    /// Record from hash, heap ID and creation order.
    pub(super) name_record: fn(u32, &[u8], u64) -> Vec<u8>,
    pub(super) order_record: fn(&[u8], u64) -> Vec<u8>,
    /// Where the name record has the hash and the heap ID.
    pub(super) hash_at: usize,
    pub(super) id_at: usize,
    /// Where the order record has the order, and its width.
    pub(super) order_at: (usize, usize),
    /// The name in a message.
    pub(super) name: fn(&[u8]) -> Result<Vec<u8>, OxiH5Error>,
}

/// Addresses of the heap, the index by name, and the index by order.
pub(super) type Addresses = [u64; 3];

/// A message to be stored.
pub(super) struct Item {
    pub(super) name: String,
    pub(super) order: u64,
    pub(super) message: Vec<u8>,
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// The names in existing storage, and the place of each in the order of creation.
pub(super) fn orders(
    changes: &Changes<'_>,
    kind: DenseKind,
    addresses: Addresses,
) -> Result<Vec<(Vec<u8>, u64)>, OxiH5Error> {
    let original = changes.original();
    let heap = FractalHeap::parse(original, addresses[0], 8)?;
    let id_len = usize::from(heap.heap_id_len());
    let (at, width) = kind.order_at;
    let mut records = read_records(original, addresses[1])?.records;
    let id = |r: &&[u8]| r.get(kind.id_at..kind.id_at + id_len).map(<[u8]>::to_vec);
    // In the order of the heap, which reads each filtered block once.
    records.sort_by_cached_key(id);
    records
        .iter()
        .map(|r| {
            let id = id(r).unwrap_or_default();
            let order = r.get(at..at + width).map_or(0, uint);
            Ok(((kind.name)(&heap.object(&id)?)?, order))
        })
        .collect()
}

/// Add `items`, replacing those with the same name. Undefined addresses make new
/// storage, with an index by order if `indexed`.
pub(super) fn add(
    changes: &mut Changes<'_>,
    kind: DenseKind,
    addresses: Addresses,
    indexed: bool,
    items: &[Item],
) -> Result<Addresses, OxiH5Error> {
    let mut found = None;
    let mut name_tree;
    let mut order_tree = None;
    let mut heap;
    if addresses[0] == UNDEFINED {
        heap = Heap::create(changes, kind.heap)?;
        let len = |record: Vec<u8>| record.len() as u16;
        let id = vec![0; usize::from(kind.heap.id_len)];
        let size = len((kind.name_record)(0, &id, 0));
        name_tree = Tree::create(changes, kind.trees[0], 512, size, 100, 40)?;
        if indexed {
            let size = len((kind.order_record)(&id, 0));
            order_tree = Some(Tree::create(changes, kind.trees[1], 512, size, 100, 40)?);
        }
    } else {
        // Nothing here has been changed yet, so the file has all of it.
        let original = changes.original();
        let records = read_records(original, addresses[1])?.records;
        let id_len = usize::from(FractalHeap::parse(original, addresses[0], 8)?.heap_id_len());
        let ids = records
            .iter()
            .filter_map(|r| r.get(kind.id_at..kind.id_at + id_len));
        heap = Heap::open(changes, addresses[0], ids)?;
        name_tree = Tree::open(changes, addresses[1])?;
        if addresses[2] != UNDEFINED {
            order_tree = Some(Tree::open(changes, addresses[2])?);
        }
        found = Some(FractalHeap::parse(original, addresses[0], 8)?);
        let expected = (kind.name_record)(0, &vec![0; id_len], 0).len();
        if name_tree.kind() != kind.trees[0] || name_tree.record_size() != expected {
            return Err(OxiH5Error::Format(format!(
                "dense storage: name index of type {} with records of {} bytes",
                name_tree.kind(),
                name_tree.record_size()
            )));
        }
    }

    // The names that this call has added, by heap ID.
    let mut added: HashMap<Vec<u8>, &str> = HashMap::new();
    for item in items {
        let id = heap.insert(changes, &item.message)?;
        let hash = link_name_hash(&item.name);
        let record = (kind.name_record)(hash, &id, item.order);
        // Records with the same hash are told apart by the names in the heap.
        let mut same_hash = Vec::new();
        for r in name_tree.matching(changes, &|r| {
            uint(&r[kind.hash_at..kind.hash_at + 4]).cmp(&u64::from(hash))
        })? {
            let old = &r[kind.id_at..kind.id_at + id.len()];
            let name = match (added.get(old), &found) {
                (Some(name), _) => name.as_bytes().to_vec(),
                (None, Some(found)) => (kind.name)(&found.object(old)?)?,
                (None, None) => {
                    return Err(OxiH5Error::Format("dense storage: unknown heap ID".into()))
                }
            };
            same_hash.push((old.to_vec(), name));
        }
        let failed = RefCell::new(None);
        let by_name = |a: &[u8], b: &[u8]| -> Ordering {
            // `b` is the new record.
            let hashes = [a, b].map(|r| uint(&r[kind.hash_at..kind.hash_at + 4]));
            if hashes[0] != hashes[1] {
                return hashes[0].cmp(&hashes[1]);
            }
            let old = &a[kind.id_at..kind.id_at + id.len()];
            match same_hash.iter().find(|(id, _)| id == old) {
                Some((_, name)) => name.as_slice().cmp(item.name.as_bytes()),
                None => {
                    *failed.borrow_mut() = Some(OxiH5Error::Format(
                        "dense storage: the name index is not sorted".into(),
                    ));
                    Ordering::Less
                }
            }
        };
        name_tree.insert(changes, &record, &by_name)?;
        if let Some(e) = failed.into_inner() {
            return Err(e);
        }
        if let Some(tree) = &mut order_tree {
            let (at, width) = kind.order_at;
            tree.insert(
                changes,
                &(kind.order_record)(&id, item.order),
                &|a: &[u8], b: &[u8]| uint(&a[at..at + width]).cmp(&uint(&b[at..at + width])),
            )?;
        }
        added.insert(id, &item.name);
    }
    Ok([
        heap.finish(changes)?,
        name_tree.address(),
        order_tree.map_or(UNDEFINED, |t| t.address()),
    ])
}
