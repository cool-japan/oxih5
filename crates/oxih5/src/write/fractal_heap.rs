//! Fractal heap writer: the object store behind dense links and attributes.
//!
//! An object header has room for a few links and attributes. Past that libhdf5
//! puts each of these messages, as an opaque object, into a **fractal heap**,
//! and version-2 B-trees ([`super::btree_v2`]) find the objects again.
//!
//! # The heap's address space
//!
//! The heap has offsets of its own. They run through a "doubling table": rows
//! of [`TABLE_WIDTH`] blocks, where rows 0 and 1 have the starting block size
//! and each later row twice that of the row before. Blocks of up to
//! [`MAX_DIRECT_BLOCK_SIZE`] are **direct** blocks and hold objects; a larger
//! one is an **indirect** block, which is a smaller table of the same kind.
//! A heap whose objects all fit one starting block has that block as its root.
//!
//! Objects are packed in heap order. One that does not fit into what is left of
//! a block opens the next block that is large enough; blocks passed over are
//! entries without an address and take no room in the file.
//!
//! An object over the heap's managed limit is **huge**: it lies in the file on
//! its own, and a version-2 B-tree of type 1 maps the key in its heap ID to its
//! place.
//!
//! # On-disk form
//!
//! The header ("FRHP", 146 bytes at 8-byte offsets and lengths):
//!
//! ```text
//!   0.. 4  signature "FRHP"          78.. 86  size of huge objects
//!   4      version = 0               86.. 94  number of huge objects
//!   5.. 7  heap ID length            94..102  size of tiny objects
//!   7.. 9  I/O filter length = 0    102..110  number of tiny objects
//!   9      flags = 0x02             110..112  table width = 4
//!  10.. 14 max managed object size  112..120  starting block size
//!  14.. 22 last huge object key     120..128  max direct block size = 65536
//!  22.. 30 huge object B-tree       128..130  max heap size, in bits
//!  30.. 38 free space in blocks     130..132  starting rows in root = 1
//!  38.. 46 free space manager       132..140  address of the root block
//!  46.. 54 managed space in heap    140..142  current rows in root
//!  54.. 62 allocated managed space  142..146  metadata checksum
//!  62.. 70 direct block iterator
//!  70.. 78 number of managed objects
//! ```
//!
//! A direct block ("FHDB") starts with signature, version, header address, its
//! offset in the heap (`max heap size bits / 8` bytes) and a checksum of the
//! whole block; an indirect block ("FHIB") has the same prefix without the
//! checksum, then one address per entry, then its checksum. Heap offsets count
//! a block's own header, so no object has offset 0.
//!
//! libhdf5 goes on inserting from the statistics in the header. "Managed space"
//! is what the root table spans, "allocated" what its existing direct blocks
//! take, "free" what is unused in all its direct blocks **including those that
//! do not exist yet**, and the iterator is the end of the last existing block
//! (0 while the root is a direct block). The free space manager is optional and
//! left undefined: libhdf5 makes one when it first needs it.

use super::image::Buf;
use oxih5_core::OxiH5Error;

use super::btree_v2::{BTreeV2Writer, INDEX_NODE_SIZE, TYPE_HUGE_OBJECTS};
use super::checksum::metadata_checksum;
use super::format::{fill_zero, write_u16_le, write_u32_le, write_u64_le};
use super::{check_size, narrow, pad8};

/// Blocks per row of the doubling table.
const TABLE_WIDTH: u64 = 4;

/// Largest direct block.
const MAX_DIRECT_BLOCK_SIZE: u64 = 65536;

/// Bytes of a heap ID that hold a managed object's length.
const ID_LENGTH_BYTES: usize = 2;

/// Heap ID type of a huge object, in bits 4-5; 0 is a managed object.
const ID_HUGE: u8 = 0x10;

/// Heap header flags: bit 1 = direct blocks carry a metadata checksum.
const FLAG_CHECKSUM_DIRECT_BLOCKS: u8 = 0x02;

/// Total size of the "FRHP" header, checksum included.
pub(super) const HEADER_SIZE: usize = 146;

/// Byte offset of the header checksum within the header.
const HEADER_CHECKSUM_OFFSET: usize = 142;

/// Bytes of a record of the huge object index: address, length, key.
const HUGE_RECORD_SIZE: usize = 24;

/// The "undefined address" sentinel.
const UNDEFINED_ADDRESS: u64 = u64::MAX;

/// How a heap divides its address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HeapParams {
    /// Bytes of every heap ID.
    id_len: usize,
    /// Size of the blocks in rows 0 and 1; a power of two.
    start_block: u64,
    /// Largest object kept in a block; a longer one is huge.
    max_managed: usize,
    /// Bits of the heap's address space; a multiple of 8.
    address_bits: u32,
}

impl HeapParams {
    /// What libhdf5 uses for the links of a group.
    pub(super) const LINKS: Self = Self {
        id_len: 7,
        start_block: 512,
        max_managed: 4096,
        address_bits: 32,
    };

    /// What libhdf5 uses for the attributes of an object.
    pub(super) const ATTRIBUTES: Self = Self {
        id_len: 8,
        start_block: 1024,
        max_managed: 4096,
        address_bits: 40,
    };

    /// The smallest heap of one direct block that holds objects of `sizes`,
    /// `None` when they need more.
    ///
    /// An object may be as large as the largest block without its header. With
    /// the size of the block itself as the limit, libhdf5 would later damage the
    /// heap when it adds an object in between.
    pub(super) fn one_block(sizes: &[usize]) -> Option<Self> {
        let mut params = Self { ..Self::LINKS };
        params.max_managed = MAX_DIRECT_BLOCK_SIZE as usize - params.block_header();
        let used = params.block_header() + sizes.iter().sum::<usize>();
        params.start_block = (used as u64).next_power_of_two().max(params.start_block);
        (params.start_block <= MAX_DIRECT_BLOCK_SIZE).then_some(params)
    }

    /// Bytes of every heap ID.
    pub(super) const fn id_len(&self) -> usize {
        self.id_len
    }

    /// Bytes of a heap offset, in heap IDs and in block headers.
    const fn offset_bytes(&self) -> usize {
        self.address_bits as usize / 8
    }

    /// Signature, version, header address, block offset: both block kinds.
    const fn table_header(&self) -> usize {
        4 + 1 + 8 + self.offset_bytes()
    }

    /// Bytes of a direct block before its first object, checksum included.
    const fn block_header(&self) -> usize {
        self.table_header() + 4
    }

    /// Bytes spanned by row 0.
    const fn first_row(&self) -> u64 {
        self.start_block * TABLE_WIDTH
    }

    /// Size of the blocks in `row`.
    const fn row_size(&self, row: u32) -> u64 {
        self.start_block << row.saturating_sub(1)
    }

    /// Offset of `row` from the start of its table.
    const fn row_offset(&self, row: u32) -> u64 {
        if row == 0 {
            0
        } else {
            self.first_row() << (row - 1)
        }
    }

    /// Rows whose blocks are direct blocks.
    const fn direct_rows(&self) -> u32 {
        MAX_DIRECT_BLOCK_SIZE.ilog2() - self.start_block.ilog2() + 2
    }

    /// Rows of a table that spans `size` bytes, a power of two.
    const fn rows_spanning(&self, size: u64) -> u32 {
        size.ilog2() - self.first_row().ilog2() + 1
    }

    /// The row that holds `within`, an offset from the start of a table.
    const fn row_at(&self, within: u64) -> u32 {
        if within < self.first_row() {
            0
        } else {
            (within / self.first_row()).ilog2() + 1
        }
    }

    /// Size of the direct block that starts at heap offset `at`.
    fn direct_block_at(&self, at: u64) -> u64 {
        let mut within = at;
        loop {
            let row = self.row_at(within);
            let size = self.row_size(row);
            if row < self.direct_rows() {
                return size;
            }
            within = (within - self.row_offset(row)) % size;
        }
    }

    /// Room for objects in all direct blocks of a table with `rows` rows.
    fn capacity(&self, rows: u32) -> u64 {
        (0..rows)
            .map(|row| {
                let size = self.row_size(row);
                TABLE_WIDTH
                    * if row < self.direct_rows() {
                        size - self.block_header() as u64
                    } else {
                        self.capacity(self.rows_spanning(size))
                    }
            })
            .sum()
    }
}

/// Where an object is.
#[derive(Debug, Clone, Copy)]
enum Place {
    /// At a heap offset, in the direct block of this index.
    Managed { offset: u64, block: usize },
    /// In the file on its own, under the key `index + 1`.
    Huge { index: usize },
}

/// One direct block.
#[derive(Debug)]
struct Block {
    /// Heap offset of its first byte.
    offset: u64,
    size: u64,
    addr: usize,
}

/// One entry of an indirect block.
#[derive(Debug, Clone, Copy)]
enum Child {
    /// A block that does not exist.
    Missing,
    /// Index of a direct block.
    Block(usize),
    /// Index of an indirect block.
    Table(usize),
}

/// One indirect block.
#[derive(Debug)]
struct Table {
    /// Heap offset of its first byte.
    offset: u64,
    children: Vec<Child>,
    addr: usize,
}

/// A fractal heap holding a fixed set of objects, laid out but not yet placed.
///
/// [`FractalHeapWriter::plan`] settles every size, [`FractalHeapWriter::assign`]
/// the addresses, and [`FractalHeapWriter::write`] emits, so that the enclosing
/// two-pass writer can reserve the heap's bytes before it knows where anything
/// is.
#[derive(Debug)]
pub(super) struct FractalHeapWriter {
    params: HeapParams,
    /// Length of each object. The bytes come only with [`Self::write`], since
    /// they contain addresses that the layout pass has yet to find.
    sizes: Vec<usize>,
    /// Place of each object, parallel to `sizes`.
    places: Vec<Place>,
    /// Direct blocks, ascending by heap offset.
    blocks: Vec<Block>,
    /// Indirect blocks, the root last; none when the root is a direct block.
    tables: Vec<Table>,
    /// Rows of the root table; 0 when the root is a direct block.
    root_rows: u32,
    /// Length and address of each huge object.
    huge: Vec<(usize, usize)>,
    huge_index: Option<BTreeV2Writer>,
    /// Address of the "FRHP" header; 0 until assigned.
    header_addr: usize,
}

impl FractalHeapWriter {
    /// Lay out a heap holding objects of `sizes`, in the order given.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the objects need more than the heap's
    /// address space, which is 4 GiB for links and 1 TiB for attributes.
    pub(super) fn plan(params: HeapParams, sizes: &[usize]) -> Result<Self, OxiH5Error> {
        let header = params.block_header() as u64;
        let mut places = Vec::with_capacity(sizes.len());
        let mut blocks: Vec<Block> = Vec::new();
        let mut huge = Vec::new();
        // First unused offset, and the end of the block it is in.
        let (mut cursor, mut end) = (0u64, 0u64);
        for &size in sizes {
            if size > params.max_managed {
                places.push(Place::Huge { index: huge.len() });
                huge.push((size, 0));
                continue;
            }
            let size = size as u64;
            if blocks.is_empty() || cursor + size > end {
                let mut at = end;
                let mut block = params.direct_block_at(at);
                while block < header + size {
                    at += block;
                    block = params.direct_block_at(at);
                }
                (cursor, end) = (at + header, at + block);
                if end > 1u64 << params.address_bits {
                    return Err(OxiH5Error::Format(format!(
                        "dense storage of {} objects exceeds the {}-bit address space of its \
                         fractal heap",
                        sizes.len(),
                        params.address_bits
                    )));
                }
                blocks.push(Block {
                    offset: at,
                    size: block,
                    addr: 0,
                });
            }
            places.push(Place::Managed {
                offset: cursor,
                block: blocks.len() - 1,
            });
            cursor += size;
        }

        let huge_index = if huge.is_empty() {
            None
        } else {
            Some(BTreeV2Writer::plan(
                TYPE_HUGE_OBJECTS,
                HUGE_RECORD_SIZE,
                huge.len(),
                INDEX_NODE_SIZE,
            )?)
        };
        let mut heap = Self {
            params,
            sizes: sizes.to_vec(),
            places,
            blocks,
            tables: Vec::new(),
            root_rows: 0,
            huge,
            huge_index,
            header_addr: 0,
        };
        if let Some(last) = heap.blocks.last() {
            if last.offset > 0 || last.size > params.start_block {
                // libhdf5 doubles the rows of the root table until it is full.
                let needed = params.row_at(last.offset) + 1;
                let max_rows = params.address_bits - params.first_row().ilog2() + 1;
                heap.root_rows = needed.next_power_of_two().min(max_rows);
                heap.build_table(0, heap.root_rows);
            }
        }
        Ok(heap)
    }

    /// Build the table of `rows` rows at heap offset `offset` and all below it;
    /// returns its index.
    fn build_table(&mut self, offset: u64, rows: u32) -> usize {
        let mut children = Vec::with_capacity((u64::from(rows) * TABLE_WIDTH) as usize);
        for row in 0..rows {
            let size = self.params.row_size(row);
            for column in 0..TABLE_WIDTH {
                let at = offset + self.params.row_offset(row) + column * size;
                let first = self.blocks.partition_point(|b| b.offset < at);
                let used = self.blocks.get(first).is_some_and(|b| b.offset < at + size);
                children.push(if !used {
                    Child::Missing
                } else if row < self.params.direct_rows() {
                    Child::Block(first)
                } else {
                    Child::Table(self.build_table(at, self.params.rows_spanning(size)))
                });
            }
        }
        self.tables.push(Table {
            offset,
            children,
            addr: 0,
        });
        self.tables.len() - 1
    }

    /// Bytes of the indirect block `table`.
    fn table_bytes(&self, table: &Table) -> usize {
        self.params.table_header() + table.children.len() * 8 + 4
    }

    /// Total bytes the heap occupies.
    pub(super) fn bytes(&self) -> usize {
        HEADER_SIZE
            + self.blocks.iter().map(|b| b.size as usize).sum::<usize>()
            + self
                .tables
                .iter()
                .map(|t| self.table_bytes(t))
                .sum::<usize>()
            + self.huge_index.as_ref().map_or(0, BTreeV2Writer::bytes)
            + self.huge.iter().map(|&(len, _)| pad8(len)).sum::<usize>()
    }

    /// Place the heap at `base`: header, direct blocks, indirect blocks, index
    /// of huge objects, huge objects.
    pub(super) fn assign(&mut self, base: usize) {
        self.header_addr = base;
        let mut at = base + HEADER_SIZE;
        for block in &mut self.blocks {
            block.addr = at;
            at += block.size as usize;
        }
        for i in 0..self.tables.len() {
            let bytes = self.table_bytes(&self.tables[i]);
            self.tables[i].addr = at;
            at += bytes;
        }
        if let Some(index) = &mut self.huge_index {
            index.assign(at);
            at += index.bytes();
        }
        for (len, addr) in &mut self.huge {
            *addr = at;
            at += pad8(*len);
        }
    }

    /// Address of the "FRHP" header.
    pub(super) fn header_addr(&self) -> u64 {
        self.header_addr as u64
    }

    /// The heap ID of the object at `index`, as a B-tree record stores it.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if `index` names no object.
    pub(super) fn heap_id(&self, index: usize) -> Result<Vec<u8>, OxiH5Error> {
        let (Some(place), Some(&size)) = (self.places.get(index), self.sizes.get(index)) else {
            return Err(OxiH5Error::Format(format!(
                "internal writer error: fractal heap has no object {index}"
            )));
        };
        let mut id = vec![0u8; self.params.id_len];
        match *place {
            Place::Managed { offset, .. } => {
                let (at, len) = id[1..].split_at_mut(self.params.offset_bytes());
                at.copy_from_slice(&offset.to_le_bytes()[..at.len()]);
                len[..ID_LENGTH_BYTES]
                    .copy_from_slice(&(size as u64).to_le_bytes()[..ID_LENGTH_BYTES]);
            }
            Place::Huge { index } => {
                id[0] = ID_HUGE;
                let key = (index as u64 + 1).to_le_bytes();
                let width = (self.params.id_len - 1).min(key.len());
                id[1..1 + width].copy_from_slice(&key[..width]);
            }
        }
        Ok(id)
    }

    /// Emit the whole heap; returns bytes written.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if `objects` are not of the number and
    /// lengths the heap was planned for: a heap ID names an offset, and an
    /// object that grew would move all others away from their IDs.
    pub(super) fn write(
        &self,
        buf: &mut dyn Buf,
        objects: &[Vec<u8>],
    ) -> Result<usize, OxiH5Error> {
        if objects.len() != self.sizes.len() {
            return Err(OxiH5Error::Format(format!(
                "internal writer error: fractal heap was planned for {} objects and given {}",
                self.sizes.len(),
                objects.len()
            )));
        }
        let total = self.bytes();
        fill_zero(buf, self.header_addr, total);

        let mut used = 0u64;
        for (index, (object, &size)) in objects.iter().zip(&self.sizes).enumerate() {
            if object.len() != size {
                return Err(OxiH5Error::Format(format!(
                    "internal writer error: fractal heap object {index} was planned at {size} \
                     bytes and is {} bytes",
                    object.len()
                )));
            }
            let at = match self.places[index] {
                Place::Managed { offset, block } => {
                    used += size as u64;
                    let block = &self.blocks[block];
                    block.addr + (offset - block.offset) as usize
                }
                Place::Huge { index } => self.huge[index].1,
            };
            buf[at..at + size].copy_from_slice(object);
        }

        let checksum_at = self.params.table_header();
        for block in &self.blocks {
            self.write_block_prefix(buf, block.addr, b"FHDB", block.offset);
            // Over the whole block, with the checksum field still zero.
            let checksum = metadata_checksum(&buf[block.addr..block.addr + block.size as usize]);
            write_u32_le(buf, block.addr + checksum_at, checksum);
        }
        for table in &self.tables {
            self.write_table(buf, table);
        }
        if let Some(index) = &self.huge_index {
            let mut records = Vec::with_capacity(self.huge.len() * HUGE_RECORD_SIZE);
            for (i, &(len, addr)) in self.huge.iter().enumerate() {
                for field in [addr as u64, len as u64, i as u64 + 1] {
                    records.extend_from_slice(&field.to_le_bytes());
                }
            }
            check_size(
                "huge object index",
                index.write(buf, &records)?,
                index.bytes(),
            )?;
        }
        self.write_header(buf, used)?;
        Ok(total)
    }

    /// Write what a direct and an indirect block begin with.
    fn write_block_prefix(&self, buf: &mut dyn Buf, at: usize, signature: &[u8; 4], offset: u64) {
        buf[at..at + 4].copy_from_slice(signature);
        // [4] version 0
        write_u64_le(buf, at + 5, self.header_addr as u64);
        let width = self.params.offset_bytes();
        buf[at + 13..at + 13 + width].copy_from_slice(&offset.to_le_bytes()[..width]);
    }

    fn write_table(&self, buf: &mut dyn Buf, table: &Table) {
        self.write_block_prefix(buf, table.addr, b"FHIB", table.offset);
        let mut at = table.addr + self.params.table_header();
        for child in &table.children {
            let addr = match *child {
                Child::Missing => UNDEFINED_ADDRESS,
                Child::Block(i) => self.blocks[i].addr as u64,
                Child::Table(i) => self.tables[i].addr as u64,
            };
            write_u64_le(buf, at, addr);
            at += 8;
        }
        let checksum = metadata_checksum(&buf[table.addr..at]);
        write_u32_le(buf, at, checksum);
    }

    /// Write the header of a heap whose managed objects take `used` bytes.
    fn write_header(&self, buf: &mut dyn Buf, used: u64) -> Result<(), OxiH5Error> {
        let params = &self.params;
        // (address of the root, managed space, free space, iterator)
        let (root, managed, free, iterator) = match (self.tables.last(), self.blocks.last()) {
            (Some(table), Some(last)) => (
                table.addr as u64,
                params.row_offset(self.root_rows),
                params.capacity(self.root_rows) - used,
                last.offset + last.size,
            ),
            (None, Some(block)) => (
                block.addr as u64,
                block.size,
                block.size - params.block_header() as u64 - used,
                0,
            ),
            _ => (UNDEFINED_ADDRESS, 0, 0, 0),
        };
        let huge_index = self
            .huge_index
            .as_ref()
            .map_or(UNDEFINED_ADDRESS, BTreeV2Writer::header_addr);
        let huge_count = self.huge.len() as u64;

        let base = self.header_addr;
        buf[base..base + 4].copy_from_slice(b"FRHP");
        write_u16_le(buf, base + 5, narrow("heap ID length", params.id_len)?);
        buf[base + 9] = FLAG_CHECKSUM_DIRECT_BLOCKS;
        write_u32_le(
            buf,
            base + 10,
            narrow("managed object limit", params.max_managed)?,
        );
        for (at, value) in [
            (14, huge_count),
            (22, huge_index),
            (30, free),
            (38, UNDEFINED_ADDRESS), // no free space manager
            (46, managed),
            (54, self.blocks.iter().map(|b| b.size).sum()),
            (62, iterator),
            (70, self.places.len() as u64 - huge_count),
            (78, self.huge.iter().map(|&(len, _)| len as u64).sum()),
            (86, huge_count),
            (112, params.start_block),
            (120, MAX_DIRECT_BLOCK_SIZE),
            (132, root),
        ] {
            write_u64_le(buf, base + at, value);
        }
        write_u16_le(buf, base + 110, TABLE_WIDTH as u16);
        write_u16_le(buf, base + 128, params.address_bits as u16);
        write_u16_le(buf, base + 130, 1); // starting rows in the root table
        write_u16_le(buf, base + 140, self.root_rows as u16);
        let checksum = metadata_checksum(&buf[base..base + HEADER_CHECKSUM_OFFSET]);
        write_u32_le(buf, base + HEADER_CHECKSUM_OFFSET, checksum);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxih5_format::fractal_heap::FractalHeap;

    fn objects(sizes: &[usize]) -> Vec<Vec<u8>> {
        sizes
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                (0..n)
                    .map(|k| (i.wrapping_mul(31) + k.wrapping_mul(7)) as u8)
                    .collect()
            })
            .collect()
    }

    fn u64_at(buf: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(buf[at..at + 8].try_into().expect("8 bytes"))
    }

    /// Write a heap at 0x400 and read every object back by its heap ID.
    fn round_trip(params: HeapParams, sizes: &[usize]) -> (FractalHeapWriter, Vec<u8>) {
        let contents = objects(sizes);
        let mut heap = FractalHeapWriter::plan(params, sizes).expect("plan");
        heap.assign(0x400);
        // Not zeroed: the writer must not depend on it.
        let mut buf = vec![0xAAu8; 0x400 + heap.bytes()];
        assert_eq!(
            heap.write(&mut buf, &contents).expect("write"),
            heap.bytes()
        );
        let parsed = FractalHeap::parse(&buf, 0x400, 8).expect("parse");
        for (i, want) in contents.iter().enumerate() {
            let id = heap.heap_id(i).expect("heap id");
            assert_eq!(id.len(), params.id_len);
            assert_eq!(&parsed.object(&id).expect("object"), want, "object {i}");
        }
        (heap, buf)
    }

    /// (free, managed, allocated, iterator, root rows) of the header at 0x400.
    fn statistics(buf: &[u8]) -> (u64, u64, u64, u64, u16) {
        let at = |n: usize| u64_at(buf, 0x400 + n);
        let rows = u16::from_le_bytes([buf[0x400 + 140], buf[0x400 + 141]]);
        (at(30), at(46), at(54), at(62), rows)
    }

    /// The statistics libhdf5 2.0.0 left behind for n soft links of 26 bytes
    /// ("link%06d" to "/x" with creation order).
    #[test]
    fn the_header_statistics_are_those_of_libhdf5() {
        for (n, want) in [
            (9, (257, 512, 512, 0, 0)),
            (40, (924, 2048, 1536, 1536, 1)),
            (100, (1328, 4096, 3072, 3072, 2)),
            (1000, (235_472, 262_144, 28_672, 28_672, 8)),
            (5000, (131_472, 262_144, 131_072, 131_072, 8)),
            (40_000, (65_904_140, 67_108_864, 1_048_576, 1_048_576, 16)),
        ] {
            let (_, buf) = round_trip(HeapParams::LINKS, &vec![26; n]);
            assert_eq!(statistics(&buf), want, "{n} links");
        }
    }

    #[test]
    fn objects_of_any_size_round_trip() {
        let mixed: Vec<usize> = (0..3000).map(|i| (i * 7919) % 5000 + 8).collect();
        for params in [HeapParams::LINKS, HeapParams::ATTRIBUTES] {
            for sizes in [
                vec![23, 15, 15, 40, 7],
                // Too large for the first rows, which stay without blocks.
                vec![4000; 3],
                vec![4096, 4097, 10, 1 << 20],
                vec![60_000; 30],
                mixed.clone(),
            ] {
                round_trip(params, &sizes);
            }
        }
    }

    /// The first object sits right after the block header, which is inside the
    /// heap's own address space, and objects pack with no padding.
    #[test]
    fn objects_pack_from_the_block_header_with_no_gaps() {
        let heap = FractalHeapWriter::plan(HeapParams::LINKS, &[23, 15, 15]).expect("plan");
        for (i, offset) in [21u8, 44, 59].into_iter().enumerate() {
            let id = heap.heap_id(i).expect("id");
            assert_eq!(id, [0, offset, 0, 0, 0, [23, 15, 15][i], 0]);
        }
        let heap = FractalHeapWriter::plan(HeapParams::ATTRIBUTES, &[23]).expect("plan");
        assert_eq!(heap.heap_id(0).expect("id"), [0, 22, 0, 0, 0, 0, 23, 0]);
    }

    /// An object that skips small blocks leaves entries without an address, and
    /// they count as managed and free but not as allocated.
    #[test]
    fn skipped_blocks_are_missing_entries() {
        let (heap, buf) = round_trip(HeapParams::LINKS, &[600]);
        assert_eq!((heap.blocks.len(), heap.tables.len()), (1, 1));
        // Row 2 begins at 4096 and has the first blocks of 1024 bytes.
        let free = 8 * (512 - 21) + 4 * (1024 - 21) + 4 * (2048 - 21) - 600;
        assert_eq!(statistics(&buf), (free, 16_384, 1024, 5120, 4));
        let table = heap.tables[0].addr + 17;
        for entry in 0..16 {
            let addr = u64_at(&buf, table + entry * 8);
            assert_eq!(addr == u64::MAX, entry != 8, "entry {entry}");
        }
    }

    /// As in libhdf5, a heap with huge objects only has no block at all.
    #[test]
    fn huge_objects_have_an_index_and_need_no_block() {
        let (heap, buf) = round_trip(HeapParams::LINKS, &[60_011; 9]);
        assert_eq!(statistics(&buf), (0, 0, 0, 0, 0));
        assert_eq!(u64_at(&buf, 0x400 + 14), 9, "last key");
        assert_eq!(u64_at(&buf, 0x400 + 78), 540_099);
        assert_eq!(u64_at(&buf, 0x400 + 86), 9);
        assert_eq!(u64_at(&buf, 0x400 + 132), u64::MAX);
        assert_eq!(heap.heap_id(2).expect("id"), [0x10, 3, 0, 0, 0, 0, 0]);
    }

    /// The shape of the releases before: the smallest single block that fits.
    #[test]
    fn one_block_grows_with_its_content() {
        let block = |sizes: &[usize]| HeapParams::one_block(sizes).map(|p| p.start_block);
        assert_eq!(block(&[23, 15]), Some(512));
        assert_eq!(block(&[512 - 21]), Some(512));
        assert_eq!(block(&[512 - 20]), Some(1024));
        assert_eq!(block(&[65536 - 21]), Some(65536));
        assert_eq!(block(&[65536 - 20]), None);
        assert_eq!(block(&[2000; 40]), None);

        let sizes = [2000; 30];
        let params = HeapParams::one_block(&sizes).expect("fits");
        let (heap, buf) = round_trip(params, &sizes);
        assert!(heap.tables.is_empty());
        assert_eq!(statistics(&buf), (5515, 65536, 65536, 0, 0));
    }

    /// The header's checksum covers its first 142 bytes, a direct block's the
    /// whole block with the field zeroed, an indirect block's what precedes it.
    #[test]
    fn the_checksums_are_the_ones_libhdf5_would_compute() {
        let (heap, buf) = round_trip(HeapParams::LINKS, &[100; 50]);
        let u32_at = |at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().expect("4 bytes"));
        assert_eq!(
            u32_at(0x400 + HEADER_CHECKSUM_OFFSET),
            metadata_checksum(&buf[0x400..0x400 + HEADER_CHECKSUM_OFFSET])
        );
        for block in &heap.blocks {
            let mut zeroed = buf[block.addr..block.addr + block.size as usize].to_vec();
            zeroed[17..21].fill(0);
            assert_eq!(u32_at(block.addr + 17), metadata_checksum(&zeroed));
        }
        for table in &heap.tables {
            let end = table.addr + heap.table_bytes(table) - 4;
            assert_eq!(u32_at(end), metadata_checksum(&buf[table.addr..end]));
        }
    }

    #[test]
    fn objects_that_differ_from_the_plan_are_refused() {
        let mut heap = FractalHeapWriter::plan(HeapParams::LINKS, &[8, 8]).expect("plan");
        heap.assign(0);
        let mut buf = vec![0u8; heap.bytes()];
        let err = heap
            .write(&mut buf, &[vec![0u8; 8], vec![0u8; 9]])
            .expect_err("length drift");
        assert!(format!("{err}").contains("planned at 8 bytes"), "{err}");
        let err = heap
            .write(&mut buf, &[vec![0u8; 8]])
            .expect_err("count drift");
        assert!(format!("{err}").contains("given 1"), "{err}");
        assert!(heap.heap_id(2).is_err());
    }

    #[test]
    fn a_heap_beyond_its_address_space_is_refused() {
        // A small address space, since 4 GiB of objects would take a while.
        let params = HeapParams {
            address_bits: 16,
            ..HeapParams::LINKS
        };
        assert!(FractalHeapWriter::plan(params, &[400; 100]).is_ok());
        let err = FractalHeapWriter::plan(params, &[400; 1000]).expect_err("too much");
        assert!(format!("{err}").contains("16-bit address space"), "{err}");
    }
}
