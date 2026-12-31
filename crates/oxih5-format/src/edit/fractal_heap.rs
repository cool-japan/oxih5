//! Adding objects to a fractal heap.
//!
//! [`crate::fractal_heap`] describes the structure. Objects go after the last
//! one in the last block, or into the next block that is large enough. Space
//! that deleted objects left is not used again: the heap's free space manager
//! would have to be kept up to date, and is dropped instead, which libhdf5
//! accepts.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::btree_v2::Tree;
use super::changes::Changes;
use super::UNDEFINED;
use crate::checksum::metadata_checksum;
use oxih5_core::OxiH5Error;

const HEADER: usize = 146;
/// Columns of the doubling table in heaps made here.
const WIDTH: u16 = 4;
const MAX_DIRECT: u64 = 65536;
/// Heaps with larger direct blocks are not changed; libhdf5 makes none.
const MAX_BLOCK: u64 = 1 << 26;

// Fields of the header.
const HUGE_KEY: usize = 14;
const HUGE_INDEX: usize = 22;
const FREE: usize = 30;
const FREE_MANAGER: usize = 38;
const MANAGED: usize = 46;
const ALLOCATED: usize = 54;
const ITERATOR: usize = 62;
const OBJECTS: usize = 70;
const HUGE_SIZE: usize = 78;
const HUGE_COUNT: usize = 86;
const ROOT: usize = 132;
const ROWS: usize = 140;

/// What tells heaps of links and of attributes apart.
#[derive(Debug, Clone, Copy)]
pub(super) struct HeapKind {
    pub(super) id_len: u16,
    pub(super) start_block: u64,
    pub(super) address_bits: u16,
}

pub(super) const LINKS: HeapKind = HeapKind {
    id_len: 7,
    start_block: 512,
    address_bits: 32,
};

pub(super) const ATTRIBUTES: HeapKind = HeapKind {
    id_len: 8,
    start_block: 1024,
    address_bits: 40,
};

/// The block that new objects go to.
#[derive(Debug, Clone, Copy)]
struct Last {
    address: u64,
    /// Offset of the block in the heap.
    offset: u64,
    size: u64,
    /// Offset in the heap after the last object.
    used: u64,
}

pub(super) struct Heap {
    address: u64,
    header: Vec<u8>,
    id_len: usize,
    max_managed: u64,
    width: u64,
    start_block: u64,
    max_direct: u64,
    address_bits: u32,
    last: Option<Last>,
    /// Direct blocks whose checksum is outdated, with their sizes.
    changed: BTreeMap<u64, u64>,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("fractal heap: {what}"))
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// Bytes needed for a number up to `max`.
fn width_of(max: u64) -> usize {
    (64 - max.leading_zeros() as usize).div_ceil(8).max(1)
}

impl Heap {
    /// Make an empty heap.
    pub(super) fn create(changes: &mut Changes<'_>, kind: HeapKind) -> Result<Self, OxiH5Error> {
        let mut header = vec![0; HEADER];
        header[..4].copy_from_slice(b"FRHP");
        header[5..7].copy_from_slice(&kind.id_len.to_le_bytes());
        header[9] = 0x02; // direct blocks have a checksum
        header[10..14].copy_from_slice(&4096u32.to_le_bytes());
        for field in [HUGE_INDEX, FREE_MANAGER, ROOT] {
            header[field..field + 8].copy_from_slice(&UNDEFINED.to_le_bytes());
        }
        header[110..112].copy_from_slice(&WIDTH.to_le_bytes());
        header[112..120].copy_from_slice(&kind.start_block.to_le_bytes());
        header[120..128].copy_from_slice(&MAX_DIRECT.to_le_bytes());
        header[128..130].copy_from_slice(&kind.address_bits.to_le_bytes());
        header[130] = 1; // rows to begin with
        let address = changes.append(&header)?;
        Self::open(changes, address, std::iter::empty())
    }

    /// Open the heap at `address`. `ids` are the heap IDs of all its objects:
    /// only they tell where the last block has room.
    pub(super) fn open<'i>(
        changes: &Changes<'_>,
        address: u64,
        ids: impl Iterator<Item = &'i [u8]>,
    ) -> Result<Self, OxiH5Error> {
        let header = changes.read(address, HEADER)?;
        if &header[..4] != b"FRHP" || header[4] != 0 {
            return Err(bad(format!("bad header {:?}", &header[..5])));
        }
        if uint(&header[7..9]) != 0 {
            return Err(OxiH5Error::NotImplemented(
                "adding to a fractal heap with filters".into(),
            ));
        }
        let mut heap = Self {
            address,
            id_len: uint(&header[5..7]) as usize,
            max_managed: uint(&header[10..14]),
            width: uint(&header[110..112]),
            start_block: uint(&header[112..120]),
            max_direct: uint(&header[120..128]),
            address_bits: uint(&header[128..130]) as u32,
            last: None,
            changed: BTreeMap::new(),
            header,
        };
        let sound = heap.width.is_power_of_two()
            && heap.start_block.is_power_of_two()
            && heap.max_direct.is_power_of_two()
            && heap.start_block <= heap.max_direct
            && heap.max_direct <= MAX_BLOCK
            && (1..=64).contains(&heap.address_bits)
            && heap.start_block > heap.block_header()
            && heap.rows() <= 64
            && heap.id_len > heap.offset_width() + heap.length_width();
        if !sound {
            return Err(bad(format!("damaged header at {address:#x}")));
        }

        if heap.get(ROOT) == UNDEFINED {
            return Ok(heap);
        }
        let (at, block) = if heap.rows() == 0 {
            (0, Some((heap.get(ROOT), 0, heap.start_block)))
        } else {
            let at = heap.get(ITERATOR).saturating_sub(1);
            (at, heap.block_at(changes, at)?)
        };
        let Some((address, offset, size)) = block else {
            return Err(bad(format!("no block at {at:#x}, where objects go next")));
        };
        let mut used = offset + heap.block_header();
        for id in ids {
            // Only managed objects are in blocks.
            if id.first().is_some_and(|b| b >> 4 == 0) {
                let (at, len) = heap.parse_id(id)?;
                used = used.max(at.saturating_add(len));
            }
        }
        heap.last = Some(Last {
            address,
            offset,
            size,
            used,
        });
        Ok(heap)
    }

    fn get(&self, field: usize) -> u64 {
        uint(&self.header[field..field + 8])
    }

    fn set(&mut self, field: usize, value: u64) {
        self.header[field..field + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn add(&mut self, field: usize, value: u64) {
        self.set(field, self.get(field).saturating_add(value));
    }

    fn rows(&self) -> u32 {
        uint(&self.header[ROWS..ROWS + 2]) as u32
    }

    fn offset_width(&self) -> usize {
        self.address_bits.div_ceil(8) as usize
    }

    fn length_width(&self) -> usize {
        width_of(self.max_direct - 1).min(width_of(self.max_managed))
    }

    /// Bytes before the entries of an indirect block.
    fn table_header(&self) -> usize {
        13 + self.offset_width()
    }

    fn has_checksums(&self) -> bool {
        self.header[9] & 0x02 != 0
    }

    /// Bytes before the objects of a direct block.
    fn block_header(&self) -> u64 {
        self.table_header() as u64 + if self.has_checksums() { 4 } else { 0 }
    }

    fn parse_id(&self, id: &[u8]) -> Result<(u64, u64), OxiH5Error> {
        let at = 1 + self.offset_width();
        let end = at + self.length_width();
        if id.len() < end {
            return Err(bad(format!("heap ID of {} bytes", id.len())));
        }
        Ok((uint(&id[1..at]), uint(&id[at..end])))
    }

    // The doubling table: rows of `width` blocks, all of the starting size in
    // rows 0 and 1, of twice the size in each row after these.

    fn row_size(&self, row: u32) -> u64 {
        1u64.checked_shl(row.saturating_sub(1))
            .and_then(|n| n.checked_mul(self.start_block))
            .unwrap_or(u64::MAX)
    }

    /// Bytes that a table of `rows` rows spans; also where the next row begins.
    fn span(&self, rows: u32) -> u64 {
        match rows {
            0 => 0,
            n => self.row_size(n).saturating_mul(self.width),
        }
    }

    fn is_direct(&self, row: u32) -> bool {
        self.row_size(row) <= self.max_direct
    }

    fn row_at(&self, within: u64) -> u32 {
        (0..64).find(|&r| within < self.span(r + 1)).unwrap_or(64)
    }

    /// Rows of a table that spans `size` bytes.
    fn rows_spanning(&self, size: u64) -> u32 {
        self.row_at(size - 1) + 1
    }

    /// Room for objects in all direct blocks of a table.
    fn capacity(&self, rows: u32) -> u64 {
        // Of a table with as many rows as the index says. An entry's table has
        // fewer rows than the one it is in.
        let mut up_to = vec![0u64];
        for row in 0..rows {
            let size = self.row_size(row);
            let one = if self.is_direct(row) {
                size - self.block_header()
            } else {
                let below = self.rows_spanning(size).min(row);
                up_to[below as usize]
            };
            let all = up_to[row as usize].saturating_add(one.saturating_mul(self.width));
            up_to.push(all);
        }
        up_to[rows as usize]
    }

    /// Row, index of the entry, and offset inside it, of an offset in a table.
    fn entry_at(&self, within: u64) -> Result<(u32, u64, u64), OxiH5Error> {
        let row = self.row_at(within);
        if row >= 64 {
            return Err(bad(format!("offset {within:#x} is out of range")));
        }
        let size = self.row_size(row);
        let after = within - self.span(row);
        Ok((
            row,
            u64::from(row) * self.width + after / size,
            after % size,
        ))
    }

    /// Size of the direct block that begins at heap offset `at`.
    fn direct_size(&self, at: u64) -> Result<u64, OxiH5Error> {
        let mut within = at;
        loop {
            let (row, _, inside) = self.entry_at(within)?;
            if self.is_direct(row) {
                return Ok(self.row_size(row));
            }
            within = inside;
        }
    }

    /// Address, offset and size of the existing direct block with `offset`.
    fn block_at(
        &self,
        changes: &Changes<'_>,
        offset: u64,
    ) -> Result<Option<(u64, u64, u64)>, OxiH5Error> {
        let (mut table, mut rows, mut within) = (self.get(ROOT), self.rows(), offset);
        loop {
            let (row, index, inside) = self.entry_at(within)?;
            if row >= rows {
                return Ok(None);
            }
            self.check_table(changes, table)?;
            let child = changes.read_u64(table + self.table_header() as u64 + index * 8)?;
            if child == UNDEFINED {
                return Ok(None);
            }
            let size = self.row_size(row);
            if self.is_direct(row) {
                return Ok(Some((child, offset - inside, size)));
            }
            let below = self.rows_spanning(size);
            if below >= rows {
                return Err(bad(format!("table at {child:#x} does not get smaller")));
            }
            (table, rows, within) = (child, below, inside);
        }
    }

    fn check_table(&self, changes: &Changes<'_>, table: u64) -> Result<(), OxiH5Error> {
        if changes.read(table, 4)? == b"FHIB" {
            return Ok(());
        }
        Err(bad(format!("no indirect block at {table:#x}")))
    }

    /// Signature, version, header address and offset, common to both kinds of
    /// block.
    fn prefix(&self, signature: &[u8; 4], offset: u64) -> Vec<u8> {
        let mut out = signature.to_vec();
        out.push(0);
        out.extend_from_slice(&self.address.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes()[..self.offset_width()]);
        out
    }

    /// Make a table without children, or with those of an old one.
    fn new_table(
        &self,
        changes: &mut Changes<'_>,
        offset: u64,
        rows: u32,
        children: &[u8],
    ) -> Result<u64, OxiH5Error> {
        let mut out = self.prefix(b"FHIB", offset);
        out.extend_from_slice(children);
        let end = self.table_header() + (u64::from(rows) * self.width * 8) as usize;
        out.resize(end, 0xFF); // undefined addresses
        out.extend_from_slice(&[0; 4]);
        let address = changes.append(&out)?;
        changes.seal(address, out.len());
        Ok(address)
    }

    /// Make the direct block at heap offset `at`, and the tables that lead to
    /// it.
    fn new_block(&mut self, changes: &mut Changes<'_>, at: u64) -> Result<(), OxiH5Error> {
        let size = self.direct_size(at)?;
        let address = changes.allocate(size as usize)?;
        changes.write(address, &self.prefix(b"FHDB", at))?;
        self.add(ALLOCATED, size);

        if at == 0 && size == self.start_block && self.get(ROOT) == UNDEFINED {
            self.set(ROOT, address);
            self.set(MANAGED, size);
            self.set(FREE, size - self.block_header());
        } else {
            self.grow_root(changes, at)?;
            let (mut table, mut rows, mut within, mut base) =
                (self.get(ROOT), self.rows(), at, 0u64);
            loop {
                self.check_table(changes, table)?;
                let (row, index, inside) = self.entry_at(within)?;
                let entry = table + self.table_header() as u64 + index * 8;
                let len = self.table_header() + (u64::from(rows) * self.width * 8) as usize + 4;
                if self.is_direct(row) {
                    changes.write(entry, &address.to_le_bytes())?;
                    changes.seal(table, len);
                    break;
                }
                base += within - inside;
                let below = self.rows_spanning(self.row_size(row));
                let mut child = changes.read_u64(entry)?;
                if child == UNDEFINED {
                    child = self.new_table(changes, base, below, &[])?;
                    changes.write(entry, &child.to_le_bytes())?;
                    changes.seal(table, len);
                }
                (table, rows, within) = (child, below, inside);
            }
            self.set(ITERATOR, at + size);
        }
        self.last = Some(Last {
            address,
            offset: at,
            size,
            used: at + self.block_header(),
        });
        Ok(())
    }

    /// Give the root table enough rows for heap offset `at`.
    fn grow_root(&mut self, changes: &mut Changes<'_>, at: u64) -> Result<(), OxiH5Error> {
        let rows = self.rows();
        let needed = self.row_at(at) + 1;
        if needed <= rows {
            return Ok(());
        }
        let most = self.address_bits + 1 - (self.width * self.start_block).ilog2();
        if needed > most {
            return Err(bad(format!(
                "no room left in {} bits of address space",
                self.address_bits
            )));
        }
        // Rows double, as in libhdf5.
        let new_rows = needed.next_power_of_two().min(most);
        let root = self.get(ROOT);
        let (children, had) = if rows > 0 {
            self.check_table(changes, root)?;
            let len = (u64::from(rows) * self.width * 8) as usize;
            let children = changes.read(root + self.table_header() as u64, len)?;
            (children, self.capacity(rows))
        } else if root == UNDEFINED {
            (Vec::new(), 0)
        } else {
            let had = self.start_block - self.block_header();
            (root.to_le_bytes().to_vec(), had)
        };
        let table = self.new_table(changes, 0, new_rows, &children)?;
        self.set(ROOT, table);
        self.header[ROWS..ROWS + 2].copy_from_slice(&(new_rows as u16).to_le_bytes());
        self.set(MANAGED, self.span(new_rows));
        self.add(FREE, self.capacity(new_rows) - had);
        Ok(())
    }

    /// Store an object and return its heap ID.
    pub(super) fn insert(
        &mut self,
        changes: &mut Changes<'_>,
        object: &[u8],
    ) -> Result<Vec<u8>, OxiH5Error> {
        let size = object.len() as u64;
        if size > self.max_managed {
            return self.insert_huge(changes, object);
        }
        let last = match self.last {
            Some(last) if last.used + size <= last.offset + last.size => last,
            before => {
                let mut at = before.map_or(0, |b| b.offset + b.size);
                loop {
                    let block = self.direct_size(at)?;
                    if block >= self.block_header() + size {
                        break;
                    }
                    at += block;
                }
                self.new_block(changes, at)?;
                self.last.ok_or_else(|| bad("no block"))?
            }
        };
        changes.write(last.address + (last.used - last.offset), object)?;
        self.changed.insert(last.address, last.size);
        self.last = Some(Last {
            used: last.used + size,
            ..last
        });
        self.set(FREE, self.get(FREE).saturating_sub(size));
        self.set(FREE_MANAGER, UNDEFINED);
        self.add(OBJECTS, 1);

        let mut id = vec![0];
        id.extend_from_slice(&last.used.to_le_bytes()[..self.offset_width()]);
        id.extend_from_slice(&size.to_le_bytes()[..self.length_width()]);
        id.resize(self.id_len, 0);
        Ok(id)
    }

    /// Store an object outside of the blocks.
    fn insert_huge(
        &mut self,
        changes: &mut Changes<'_>,
        object: &[u8],
    ) -> Result<Vec<u8>, OxiH5Error> {
        let address = changes.append(object)?;
        let len = object.len() as u64;
        let mut id = vec![0x10];
        self.add(HUGE_SIZE, len);
        self.add(HUGE_COUNT, 1);
        if self.id_len > 16 {
            // Room for the place itself.
            id.extend_from_slice(&address.to_le_bytes());
            id.extend_from_slice(&len.to_le_bytes());
            id.resize(self.id_len, 0);
            return self.index_huge(changes, address, len, 0).map(|()| id);
        }
        let key = self.get(HUGE_KEY) + 1;
        let width = (self.id_len - 1).min(8);
        if width_of(key) > width {
            return Err(bad("no keys left for huge objects"));
        }
        self.set(HUGE_KEY, key);
        id.extend_from_slice(&key.to_le_bytes()[..width]);
        id.resize(self.id_len, 0);
        self.index_huge(changes, address, len, key).map(|()| id)
    }

    fn index_huge(
        &mut self,
        changes: &mut Changes<'_>,
        address: u64,
        len: u64,
        key: u64,
    ) -> Result<(), OxiH5Error> {
        // With keys the records are (address, length, key) by key, otherwise
        // (address, length) by address.
        let has_key = key != 0;
        let mut record = address.to_le_bytes().to_vec();
        record.extend_from_slice(&len.to_le_bytes());
        if has_key {
            record.extend_from_slice(&key.to_le_bytes());
        }
        let mut tree = match self.get(HUGE_INDEX) {
            UNDEFINED => {
                let kind = if has_key { 1 } else { 3 };
                Tree::create(changes, kind, 512, record.len() as u16, 100, 40)?
            }
            tree => Tree::open(changes, tree)?,
        };
        let order = move |a: &[u8], b: &[u8]| -> Ordering {
            let at = if has_key { 16..24 } else { 0..8 };
            uint(&a[at.clone()]).cmp(&uint(&b[at]))
        };
        tree.insert(changes, &record, &order)?;
        self.set(HUGE_INDEX, tree.address());
        Ok(())
    }

    /// Write the header and the checksums.
    pub(super) fn finish(mut self, changes: &mut Changes<'_>) -> Result<u64, OxiH5Error> {
        if self.has_checksums() {
            let at = self.table_header();
            for (&address, &size) in &self.changed {
                let mut block = changes.read(address, size as usize)?;
                block[at..at + 4].fill(0);
                let sum = metadata_checksum(&block).to_le_bytes();
                changes.write(address + at as u64, &sum)?;
            }
        }
        self.header.truncate(HEADER - 4);
        changes.write(self.address, &self.header)?;
        changes.seal(self.address, HEADER);
        Ok(self.address)
    }
}
