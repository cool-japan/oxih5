//! Dense storage: the messages of many links, or many attributes, in a fractal
//! heap with an index by name and, on request, one by creation order.
//!
//! Links and attributes differ only in the heap's parameters and in the records
//! of the indexes:
//!
//! ```text
//! type 5, link by name        name hash 4, heap ID 7
//! type 6, link by order       creation order 8, heap ID 7
//! type 8, attribute by name   heap ID 8, message flags 1, creation order 4, name hash 4
//! type 9, attribute by order  heap ID 8, message flags 1, creation order 4
//! ```
//!
//! An index by name is sorted by the hash of the name and, where hashes are
//! equal, by the bytes of the names, which libhdf5 then compares.

use super::image::Buf;
use oxih5_core::OxiH5Error;

use super::btree_v2::{
    BTreeV2Writer, INDEX_NODE_SIZE, TYPE_ATTRIBUTE_NAME, TYPE_ATTRIBUTE_ORDER, TYPE_LINK_NAME,
    TYPE_LINK_ORDER,
};
use super::checksum::link_name_hash;
use super::fractal_heap::{FractalHeapWriter, HeapParams};
use super::{check_size, narrow, pad8};

/// Largest object header message; what is longer needs dense storage.
///
/// Version-1 headers pad messages to 8 bytes and count the padding.
pub(super) const fn fits_header_message(body_size: usize) -> bool {
    pad8(body_size) <= u16::MAX as usize
}

/// Where dense storage is, in the order the Link Info and Attribute Info
/// messages have the addresses; undefined unless there is any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DenseAddrs {
    /// The fractal heap.
    pub(super) heap: u64,
    /// The index by name.
    pub(super) name_index: u64,
    /// The index by creation order.
    pub(super) order_index: u64,
}

impl Default for DenseAddrs {
    fn default() -> Self {
        Self {
            heap: u64::MAX,
            name_index: u64::MAX,
            order_index: u64::MAX,
        }
    }
}

/// One link or attribute, as far as the layout pass knows it.
pub(super) struct DenseEntry<'a> {
    pub(super) name: &'a str,
    /// Length of its message.
    pub(super) size: usize,
    pub(super) creation_order: u64,
}

/// A tree with its records.
struct Index {
    tree: BTreeV2Writer,
    records: Vec<u8>,
}

impl Index {
    /// An index with one record for each entry named by `order`.
    fn plan(
        kind: u8,
        record_size: usize,
        node_size: usize,
        order: &[usize],
        mut record: impl FnMut(usize, &mut Vec<u8>) -> Result<(), OxiH5Error>,
    ) -> Result<Self, OxiH5Error> {
        let tree = BTreeV2Writer::plan(kind, record_size, order.len(), node_size)?;
        let mut records = Vec::with_capacity(order.len() * record_size);
        for &entry in order {
            record(entry, &mut records)?;
        }
        Ok(Self { tree, records })
    }

    /// The smallest single leaf for `count` link names, in units of 512 bytes.
    ///
    /// The only shape before 0.3.0; goes with [`HeapParams::one_block`].
    fn one_leaf(count: usize) -> usize {
        (10 + count * 11).next_multiple_of(INDEX_NODE_SIZE)
    }
}

/// The dense storage of one object's links or attributes.
pub(super) struct DenseStorage {
    heap: FractalHeapWriter,
    name_index: Index,
    order_index: Option<Index>,
}

impl DenseStorage {
    /// Lay out the links of a group.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the messages exceed the 4 GiB that a
    /// link heap can address.
    pub(super) fn links(entries: &[DenseEntry<'_>], indexed: bool) -> Result<Self, OxiH5Error> {
        let sizes: Vec<usize> = entries.iter().map(|e| e.size).collect();
        // Groups that could be written before 0.3.0 keep their bytes.
        let (params, node_size) = match HeapParams::one_block(&sizes) {
            Some(params) if !indexed && entries.len() <= usize::from(u16::MAX) => {
                (params, Index::one_leaf(entries.len()))
            }
            _ => (HeapParams::LINKS, INDEX_NODE_SIZE),
        };
        let heap = FractalHeapWriter::plan(params, &sizes)?;
        let id_len = params.id_len();
        let (by_name, hashes) = name_order(entries);
        let name_index = Index::plan(TYPE_LINK_NAME, 4 + id_len, node_size, &by_name, |i, out| {
            out.extend_from_slice(&hashes[i].to_le_bytes());
            out.extend_from_slice(&heap.heap_id(i)?);
            Ok(())
        })?;
        let order_index = if indexed {
            Some(Index::plan(
                TYPE_LINK_ORDER,
                8 + id_len,
                INDEX_NODE_SIZE,
                &creation_order(entries),
                |i, out| {
                    out.extend_from_slice(&entries[i].creation_order.to_le_bytes());
                    out.extend_from_slice(&heap.heap_id(i)?);
                    Ok(())
                },
            )?)
        } else {
            None
        };
        Ok(Self {
            heap,
            name_index,
            order_index,
        })
    }

    /// Lay out the attributes of an object.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the messages exceed the 1 TiB that an
    /// attribute heap can address.
    pub(super) fn attributes(
        entries: &[DenseEntry<'_>],
        indexed: bool,
    ) -> Result<Self, OxiH5Error> {
        let sizes: Vec<usize> = entries.iter().map(|e| e.size).collect();
        let params = HeapParams::ATTRIBUTES;
        let heap = FractalHeapWriter::plan(params, &sizes)?;
        let (by_name, hashes) = name_order(entries);
        let common = |i: usize, out: &mut Vec<u8>| -> Result<(), OxiH5Error> {
            let order: u32 = narrow(
                "attribute creation order",
                entries[i].creation_order as usize,
            )?;
            out.extend_from_slice(&heap.heap_id(i)?);
            out.push(0); // message flags
            out.extend_from_slice(&order.to_le_bytes());
            Ok(())
        };
        let name_index = Index::plan(
            TYPE_ATTRIBUTE_NAME,
            params.id_len() + 9,
            INDEX_NODE_SIZE,
            &by_name,
            |i, out| {
                common(i, out)?;
                out.extend_from_slice(&hashes[i].to_le_bytes());
                Ok(())
            },
        )?;
        let order_index = if indexed {
            Some(Index::plan(
                TYPE_ATTRIBUTE_ORDER,
                params.id_len() + 5,
                INDEX_NODE_SIZE,
                &creation_order(entries),
                common,
            )?)
        } else {
            None
        };
        Ok(Self {
            heap,
            name_index,
            order_index,
        })
    }

    fn unpadded_bytes(&self) -> usize {
        self.heap.bytes()
            + self.name_index.tree.bytes()
            + self.order_index.as_ref().map_or(0, |i| i.tree.bytes())
    }

    /// Place the heap and its indexes at `current` and move it past them.
    pub(super) fn assign(&mut self, current: &mut usize) {
        let mut at = *current;
        self.heap.assign(at);
        at += self.heap.bytes();
        self.name_index.tree.assign(at);
        at += self.name_index.tree.bytes();
        if let Some(index) = &mut self.order_index {
            index.tree.assign(at);
        }
        *current += pad8(self.unpadded_bytes());
    }

    /// The addresses for the message that refers to this storage.
    pub(super) fn addrs(&self) -> DenseAddrs {
        DenseAddrs {
            heap: self.heap.header_addr(),
            name_index: self.name_index.tree.header_addr(),
            order_index: self
                .order_index
                .as_ref()
                .map_or(u64::MAX, |i| i.tree.header_addr()),
        }
    }

    /// Emit everything; `objects` are the messages in the order of the entries.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the messages are not those planned for.
    pub(super) fn write(
        &self,
        buf: &mut dyn Buf,
        what: &str,
        objects: &[Vec<u8>],
    ) -> Result<(), OxiH5Error> {
        let mut wrote = self.heap.write(buf, objects)?;
        for index in std::iter::once(&self.name_index).chain(&self.order_index) {
            wrote += index.tree.write(buf, &index.records)?;
        }
        check_size(what, wrote, self.unpadded_bytes())
    }
}

/// The entries in the order of a name index, and the hash of each entry's name.
fn name_order(entries: &[DenseEntry<'_>]) -> (Vec<usize>, Vec<u32>) {
    let hashes: Vec<u32> = entries.iter().map(|e| link_name_hash(e.name)).collect();
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_unstable_by_key(|&i| (hashes[i], entries[i].name.as_bytes()));
    (order, hashes)
}

/// The entries by creation order.
fn creation_order(entries: &[DenseEntry<'_>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_unstable_by_key(|&i| entries[i].creation_order);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(names: &[&'static str]) -> Vec<DenseEntry<'static>> {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| DenseEntry {
                name,
                size: 20,
                creation_order: 10 - i as u64,
            })
            .collect()
    }

    /// "ds07" has the hash libhdf5 computed for it, and "k0030504" and
    /// "k0279451" have the same one.
    #[test]
    fn a_name_index_is_sorted_by_hash_and_then_by_name() {
        let (order, hashes) = name_order(&entries(&["k0279451", "ds07", "k0030504"]));
        assert_eq!(hashes[1], 0x0613_6c62);
        assert_eq!(hashes[0], hashes[2]);
        let same = if hashes[0] < hashes[1] {
            [2, 0, 1]
        } else {
            [1, 2, 0]
        };
        assert_eq!(order, same);
    }

    #[test]
    fn an_order_index_is_sorted_by_creation_order() {
        assert_eq!(creation_order(&entries(&["a", "b", "c"])), [2, 1, 0]);
    }

    /// The first record of libhdf5's type-8 tree for `attrs['s']` of a file
    /// with untracked order: heap ID, flags, order 0xFFFF, hash.
    #[test]
    fn an_attribute_record_matches_libhdf5() {
        let entry = DenseEntry {
            name: "s",
            size: 0x23,
            creation_order: 0xFFFF,
        };
        let dense = DenseStorage::attributes(&[entry], false).expect("plan");
        let want = [
            0x00, 0x16, 0, 0, 0, 0, 0x23, 0, 0, 0xFF, 0xFF, 0, 0, 0xF3, 0x4F, 0x87, 0x91,
        ];
        assert_eq!(dense.name_index.records, want);
        assert!(dense.order_index.is_none());
    }
}
