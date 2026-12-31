//! Reading objects from a fractal heap (signature "FRHP").
//!
//! The heap holds the links and attributes of an object once they no longer fit
//! into its header, and the messages a file shares between objects. An object
//! is found by the heap ID that an index holds for it:
//!
//! * a **managed** object lives in one of the heap's blocks, which form a
//!   "doubling table": rows of blocks whose size doubles from row to row, with
//!   further tables ("indirect blocks") where a block would be too large;
//! * a **huge** object has a place of its own in the file;
//! * a **tiny** object is inside the heap ID itself.

use std::sync::{Mutex, OnceLock};

use crate::btree_v2_walk::read_records;
use oxih5_core::{FilterPipeline, OxiH5Error};

/// The filters the heap's direct blocks and huge objects are stored with.
#[derive(Debug, Clone)]
struct FhIoFilter {
    /// Stored size of the root block when that is a direct block.
    filtered_root_size: u64,
    /// Filters that were skipped for that root block.
    filter_mask: u32,
    pipeline: FilterPipeline,
}

/// A direct block as the doubling table points at it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectBlock {
    address: u64,
    /// Size in the heap's address space, which is its size without filters.
    size: u64,
    /// Stored size and skipped filters, in a heap with filters.
    filtered: Option<(u64, u32)>,
}

/// Fractal heap reader.
///
/// Borrows the file bytes; nothing is copied until an object is read.
#[derive(Debug)]
pub struct FractalHeap<'a> {
    file_data: &'a [u8],
    header_address: u64,
    heap_id_len: u16,
    max_managed_obj_size: u32,
    /// Index of huge objects that their heap IDs do not locate directly.
    huge_index_address: u64,
    /// Address of the root direct/indirect block (u64::MAX = empty).
    root_block_address: u64,
    starting_block_size: u64,
    max_direct_block_size: u64,
    /// Blocks per row.
    table_width: u16,
    /// Bits of the heap's address space.
    max_heap_size_bits: u16,
    root_indirect_rows: u16,
    /// Rows of the root indirect block; 0 when the root is a direct block.
    current_rows: u16,
    io_filter: Option<FhIoFilter>,
    /// The direct block decoded last. Neighbouring objects share a block, and
    /// decompressing it once per object would be quadratic.
    decoded: Mutex<Option<(DirectBlock, Vec<u8>)>>,
    huge_index: OnceLock<Vec<&'a [u8]>>,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("FractalHeap: {what}"))
}

/// An unsigned little-endian number of up to eight bytes.
fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .take(8)
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// `len` bytes at `address`.
fn slice_at(file: &[u8], address: u64, len: u64) -> Result<&[u8], OxiH5Error> {
    usize::try_from(address)
        .ok()
        .zip(usize::try_from(len).ok())
        .and_then(|(a, n)| file.get(a..a.checked_add(n)?))
        .ok_or_else(|| bad(format!("{len} bytes at {address:#x} are outside the file")))
}

/// Bytes needed for a number up to `max`.
fn width_of(max: u64) -> usize {
    (64 - max.leading_zeros() as usize).div_ceil(8).max(1)
}

impl<'a> FractalHeap<'a> {
    /// Parse the heap whose header is at `header_address`.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] for a damaged header, and
    /// [`OxiH5Error::NotImplemented`] when `size_of_offsets` is not 8.
    pub fn parse(
        file_data: &'a [u8],
        header_address: u64,
        size_of_offsets: u8,
    ) -> Result<Self, OxiH5Error> {
        if size_of_offsets != 8 {
            return Err(OxiH5Error::NotImplemented(format!(
                "fractal heap with addresses of {size_of_offsets} bytes"
            )));
        }
        // sig 4, version 1, ID length 2, filter length 2, flags 1, max managed
        // size 4, next huge ID 8, huge index 8, then nine statistics of 8 bytes
        // up to the doubling table at 110, and the end of the fixed part at 142.
        let d = slice_at(file_data, header_address, 142)?;
        if &d[..4] != b"FRHP" {
            return Err(bad(format!(
                "bad signature {:?} at {header_address:#x}",
                &d[..4]
            )));
        }
        if d[4] != 0 {
            return Err(bad(format!("unsupported version {}", d[4])));
        }
        let u16_at = |at: usize| u16::from_le_bytes([d[at], d[at + 1]]);
        let heap_id_len = u16_at(5);
        let filter_len = u16_at(7);

        let io_filter = if filter_len > 0 {
            let at = header_address.saturating_add(142);
            let block = slice_at(file_data, at, 12 + u64::from(filter_len))?;
            Some(FhIoFilter {
                filtered_root_size: uint(&block[..8]),
                filter_mask: uint(&block[8..12]) as u32,
                pipeline: crate::message::parse_filter_pipeline(&block[12..])?,
            })
        } else {
            None
        };

        let heap = Self {
            file_data,
            header_address,
            heap_id_len,
            max_managed_obj_size: uint(&d[10..14]) as u32,
            huge_index_address: uint(&d[22..30]),
            table_width: u16_at(110),
            starting_block_size: uint(&d[112..120]),
            max_direct_block_size: uint(&d[120..128]),
            max_heap_size_bits: u16_at(128),
            root_indirect_rows: u16_at(130),
            root_block_address: uint(&d[132..140]),
            current_rows: u16_at(140),
            io_filter,
            decoded: Mutex::new(None),
            huge_index: OnceLock::new(),
        };
        if heap_id_len < 2
            || heap.table_width == 0
            || !heap.starting_block_size.is_power_of_two()
            || !heap.max_direct_block_size.is_power_of_two()
            || heap.max_heap_size_bits > 64
        {
            return Err(bad(format!("damaged header at {header_address:#x}")));
        }
        Ok(heap)
    }

    /// The address this heap header was parsed from.
    pub fn header_address(&self) -> u64 {
        self.header_address
    }

    /// Byte length of every heap ID produced by this heap.
    ///
    /// The file has two bytes for it, but heaps of links and attributes use IDs
    /// of 7 and 8 bytes; a longer one than 255 is reported as 255.
    pub fn heap_id_len(&self) -> u8 {
        u8::try_from(self.heap_id_len).unwrap_or(u8::MAX)
    }

    /// Width of the doubling table (number of columns per row).
    pub fn table_width(&self) -> u16 {
        self.table_width
    }

    /// Starting number of rows declared in the root indirect block header.
    pub fn root_indirect_rows(&self) -> u16 {
        self.root_indirect_rows
    }

    /// Read the object that `heap_id` stands for, however it is stored.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the ID or what it leads to is damaged.
    pub fn object(&self, heap_id: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
        let id = heap_id
            .get(..usize::from(self.heap_id_len))
            .ok_or_else(|| bad(format!("heap ID of {} bytes", heap_id.len())))?;
        match (id[0] >> 6, (id[0] >> 4) & 3) {
            (0, 0) => {
                let (offset, size) = self.parse_heap_id(id)?;
                self.read_object(offset, size)
            }
            (0, 1) => self.huge_object(&id[1..]),
            (0, 2) => tiny_object(id),
            (version, kind) => Err(bad(format!("heap ID of version {version}, type {kind}"))),
        }
    }

    /// Parse a managed-type heap ID into `(heap_offset, object_size)`.
    ///
    /// ```text
    /// byte 0           version (bits 6-7, 0) and type (bits 4-5, 0 = managed)
    /// offset           as many bytes as the heap's address space needs
    /// length           as many bytes as the largest managed object needs
    /// ```
    pub fn parse_heap_id(&self, heap_id: &[u8]) -> Result<(u64, usize), OxiH5Error> {
        let id = heap_id
            .get(..usize::from(self.heap_id_len))
            .ok_or_else(|| bad(format!("heap ID of {} bytes", heap_id.len())))?;
        if id[0] >> 4 != 0 {
            return Err(bad(format!("heap ID {:#x} is not a managed object", id[0])));
        }
        let offset_size = self.offset_width();
        // The largest direct block bounds the length, unless the header has a
        // lower limit.
        let length_size = width_of(self.max_direct_block_size.saturating_sub(1))
            .min(width_of(u64::from(self.max_managed_obj_size)).max(1));
        let length_size = if self.max_managed_obj_size == 0 {
            id.len().saturating_sub(1 + offset_size)
        } else {
            length_size
        };
        let body = id
            .get(1..1 + offset_size + length_size)
            .ok_or_else(|| bad(format!("heap ID of {} bytes is too short", id.len())))?;
        let (offset, length) = body.split_at(offset_size);
        let length = usize::try_from(uint(length)).map_err(|_| bad("object size out of range"))?;
        Ok((uint(offset), length))
    }

    /// Read a managed object by its offset in the heap and its size.
    pub fn read_object(&self, heap_offset: u64, object_size: usize) -> Result<Vec<u8>, OxiH5Error> {
        if self.root_block_address == u64::MAX {
            return Err(OxiH5Error::NotFound("fractal heap: heap is empty".into()));
        }
        let (block, within) = self.locate(heap_offset)?;
        // Offsets count from the block's first byte, its header included.
        let start = usize::try_from(within).map_err(|_| bad("offset out of range"))?;
        let take = |bytes: &[u8]| {
            start
                .checked_add(object_size)
                .and_then(|end| bytes.get(start..end))
                .map(<[u8]>::to_vec)
                .ok_or_else(|| {
                    bad(format!(
                        "object of {object_size} bytes at {within} in a block of {} bytes",
                        bytes.len()
                    ))
                })
        };

        let Some(filter) = &self.io_filter else {
            let bytes = slice_at(self.file_data, block.address, block.size)?;
            check_direct_signature(bytes)?;
            return take(bytes);
        };
        let mut decoded = self
            .decoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, bytes)) = decoded.as_ref().filter(|(b, _)| *b == block) {
            return take(bytes);
        }
        let (stored, mask) = block.filtered.unwrap_or((block.size, 0));
        let bytes = self.unfilter(filter, block.address, stored, mask, block.size)?;
        check_direct_signature(&bytes)?;
        let object = take(&bytes);
        *decoded = Some((block, bytes));
        object
    }

    fn unfilter(
        &self,
        filter: &FhIoFilter,
        address: u64,
        stored: u64,
        mask: u32,
        size: u64,
    ) -> Result<Vec<u8>, OxiH5Error> {
        let size = usize::try_from(size).map_err(|_| bad("block size out of range"))?;
        let bytes = crate::filters::apply_pipeline_sized(
            slice_at(self.file_data, address, stored)?,
            &filter.pipeline,
            mask,
            1,
            Some(size),
        )?;
        if bytes.len() < size {
            return Err(bad(format!(
                "{} bytes at {address:#x} after decoding, expected {size}",
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    // -----------------------------------------------------------------------
    // Huge objects
    // -----------------------------------------------------------------------

    fn huge_object(&self, id: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
        // address 8, length 8, and with filters: mask 4, decoded size 8.
        let entry_len = if self.io_filter.is_some() { 28 } else { 16 };
        // The ID has the place itself when it is long enough, else a key.
        let entry = match id.get(..entry_len) {
            Some(entry) => entry,
            None => {
                let key = uint(&id[..id.len().min(8)]);
                self.huge_entries()?
                    .iter()
                    .find(|r| r.len() == entry_len + 8 && uint(&r[entry_len..]) == key)
                    .map(|r| &r[..entry_len])
                    .ok_or_else(|| bad(format!("no huge object with ID {key}")))?
            }
        };
        let (address, stored) = (uint(&entry[..8]), uint(&entry[8..16]));
        match &self.io_filter {
            Some(filter) => {
                let mask = uint(&entry[16..20]) as u32;
                self.unfilter(filter, address, stored, mask, uint(&entry[20..28]))
            }
            None => slice_at(self.file_data, address, stored).map(<[u8]>::to_vec),
        }
    }

    fn huge_entries(&self) -> Result<&[&'a [u8]], OxiH5Error> {
        if let Some(records) = self.huge_index.get() {
            return Ok(records);
        }
        let tree = read_records(self.file_data, self.huge_index_address)?;
        if !matches!(tree.kind, 1 | 2) {
            return Err(bad(format!("huge object index of type {}", tree.kind)));
        }
        Ok(self.huge_index.get_or_init(|| tree.records))
    }

    // -----------------------------------------------------------------------
    // Doubling table
    // -----------------------------------------------------------------------

    /// Bytes of an offset in the heap's address space, in heap IDs and in the
    /// "Block Offset" of a block's header.
    fn offset_width(&self) -> usize {
        usize::from(self.max_heap_size_bits).div_ceil(8).max(1)
    }

    /// Rows of the doubling table whose blocks hold objects.
    fn num_direct_rows(&self) -> u16 {
        (0..64)
            .find(|&row| self.block_size_for_row(row) > self.max_direct_block_size)
            .unwrap_or(64)
    }

    /// Block size for the given row index in the doubling table.
    ///
    /// Rows 0 and 1 both use the starting block size; from row 2 onward the
    /// size doubles with each row.
    pub fn block_size_for_row(&self, row: u16) -> u64 {
        1u64.checked_shl(u32::from(row.saturating_sub(1)))
            .and_then(|factor| self.starting_block_size.checked_mul(factor))
            .unwrap_or(u64::MAX)
    }

    /// Rows of an indirect block that covers `block_size` bytes of the heap.
    fn compute_indirect_nrows(&self, block_size: u64) -> u16 {
        let mut covered = 0u64;
        for row in 0..64 {
            let blocks = u64::from(self.table_width);
            covered = covered.saturating_add(blocks.saturating_mul(self.block_size_for_row(row)));
            if covered >= block_size {
                return row + 1;
            }
        }
        64
    }

    /// The direct block that holds `heap_offset`, and the offset inside it.
    fn locate(&self, heap_offset: u64) -> Result<(DirectBlock, u64), OxiH5Error> {
        let filtered = self.io_filter.as_ref();
        if self.current_rows == 0 {
            let block = DirectBlock {
                address: self.root_block_address,
                size: self.starting_block_size,
                filtered: filtered.map(|f| (f.filtered_root_size, f.filter_mask)),
            };
            return Ok((block, heap_offset));
        }

        let width = u64::from(self.table_width);
        let direct_rows = self.num_direct_rows();
        let direct_len = if filtered.is_some() { 20 } else { 8 };
        let (mut table, mut rows, mut within) =
            (self.root_block_address, self.current_rows, heap_offset);
        // Every step leads to a table that covers a smaller part of the heap.
        loop {
            let mut row = 0;
            while row < rows {
                let span = width.saturating_mul(self.block_size_for_row(row));
                if within < span {
                    break;
                }
                within -= span;
                row += 1;
            }
            if row >= rows {
                return Err(bad(format!(
                    "offset {heap_offset:#x} is beyond the table at {table:#x}"
                )));
            }
            let size = self.block_size_for_row(row);
            let index = u64::from(row) * width + within / size;
            within %= size;

            // Entries of direct blocks come first; with filters they also have
            // the stored size and the filter mask.
            let direct_entries = u64::from(direct_rows) * width;
            let direct = index.min(direct_entries);
            let entry_at =
                13 + self.offset_width() as u64 + direct * direct_len + (index - direct) * 8;
            let entry_len = if row < direct_rows { direct_len } else { 8 };
            let bytes = slice_at(self.file_data, table, entry_at + entry_len)?;
            if &bytes[..4] != b"FHIB" {
                return Err(bad(format!(
                    "FHIB: bad signature {:?} at {table:#x}",
                    &bytes[..4]
                )));
            }
            let entry = &bytes[bytes.len() - entry_len as usize..];
            let address = uint(&entry[..8]);
            if address == u64::MAX {
                return Err(bad(format!(
                    "offset {heap_offset:#x} is in a block that does not exist"
                )));
            }
            if row < direct_rows {
                let block = DirectBlock {
                    address,
                    size,
                    filtered: filtered.map(|_| (uint(&entry[8..16]), uint(&entry[16..20]) as u32)),
                };
                return Ok((block, within));
            }
            let below = self.compute_indirect_nrows(size);
            if below >= rows {
                return Err(bad(format!("table at {address:#x} does not get smaller")));
            }
            (table, rows) = (address, below);
        }
    }
}

fn check_direct_signature(block: &[u8]) -> Result<(), OxiH5Error> {
    if block.get(..4) == Some(b"FHDB") {
        return Ok(());
    }
    Err(bad("FHDB: bad signature of a direct block"))
}

/// An object inside its heap ID: `length - 1` in 4 bits, or in 12 when the ID
/// has room for more than 16 bytes.
fn tiny_object(id: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
    let low = usize::from(id[0] & 0x0F);
    let (len, data) = if id.len() - 1 <= 16 {
        (low + 1, &id[1..])
    } else {
        ((low << 8 | usize::from(id[1])) + 1, &id[2..])
    };
    data.get(..len)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| bad(format!("tiny object of {len} bytes in its heap ID")))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal FRHP header buffer for use in tests.
    ///
    /// Field offsets match the empirically-verified layout used by libhdf5 / h5py:
    /// - [108-109] = reserved (2 bytes, zero)
    /// - [110-111] = table_width
    /// - [112-119] = starting_block_size
    /// - [120-127] = max_direct_block_size
    /// - [128-129] = max_heap_size_bits
    /// - [130-131] = root_indirect_rows
    /// - [132-139] = root_block_address
    /// - [140-141] = current_rows
    #[allow(clippy::too_many_arguments)]
    fn make_minimal_frhp(
        heap_id_len: u8,
        max_managed_obj_size: u32,
        table_width: u16,
        starting_block_size: u64,
        max_direct_block_size: u64,
        max_heap_size_bits: u16,
        root_indirect_rows: u16,
        root_block_address: u64,
        current_rows: u16,
    ) -> Vec<u8> {
        let mut data = vec![0u8; 256];
        data[0..4].copy_from_slice(b"FRHP");
        data[4] = 0; // version
        data[5] = heap_id_len;
        // Bytes 5–6: heap ID length (high byte 0); 7–8: I/O filters' encoded
        // length (0 = unfiltered).  Kept explicitly zero so tests that do not
        // exercise filters never accidentally trigger filter parsing.
        data[6] = 0;
        data[7] = 0;
        data[8] = 0;
        // `max_managed_obj_size` is retained by the reader only for debug output
        // (dead code) and is not read back by any test, so it is not written to
        // avoid colliding with the I/O-filter-length field above.
        let _ = max_managed_obj_size;
        // Offsets 12..110 are other heap statistics (zeroed) + 2-byte reserved field at 108
        data[110..112].copy_from_slice(&table_width.to_le_bytes());
        data[112..120].copy_from_slice(&starting_block_size.to_le_bytes());
        data[120..128].copy_from_slice(&max_direct_block_size.to_le_bytes());
        data[128..130].copy_from_slice(&max_heap_size_bits.to_le_bytes());
        data[130..132].copy_from_slice(&root_indirect_rows.to_le_bytes());
        data[132..140].copy_from_slice(&root_block_address.to_le_bytes());
        data[140..142].copy_from_slice(&current_rows.to_le_bytes());
        data
    }

    #[test]
    fn test_bad_signature() {
        let data = vec![0u8; 256];
        assert!(FractalHeap::parse(&data, 0, 8).is_err());
    }

    #[test]
    fn test_unsupported_version() {
        let mut data = vec![0u8; 256];
        data[0..4].copy_from_slice(b"FRHP");
        data[4] = 1; // non-zero version
        let result = FractalHeap::parse(&data, 0, 8);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("version"));
    }

    /// Forward HDF5 shuffle: group byte `j` of every `elem_size`-byte element.
    /// (Inverse of `filters::unshuffle`, used only to build test fixtures.)
    fn forward_shuffle(data: &[u8], elem_size: usize) -> Vec<u8> {
        let n = data.len() / elem_size;
        let mut out = vec![0u8; data.len()];
        for e in 0..n {
            for j in 0..elem_size {
                out[j * n + e] = data[e * elem_size + j];
            }
        }
        out
    }

    /// Build a version-1 filter pipeline message describing a single shuffle
    /// filter (id 2) with `elem_size` as its client-data word.
    fn shuffle_pipeline_msg(elem_size: u32) -> Vec<u8> {
        let mut m = vec![0u8; 8]; // version(1)+nfilters(1)+reserved(6)
        m[0] = 1; // version
        m[1] = 1; // nfilters
        m.extend_from_slice(&2u16.to_le_bytes()); // filter id = shuffle
        m.extend_from_slice(&0u16.to_le_bytes()); // name_len
        m.extend_from_slice(&0u16.to_le_bytes()); // flags
        m.extend_from_slice(&1u16.to_le_bytes()); // ndata = 1
        m.extend_from_slice(&elem_size.to_le_bytes()); // client_data[0]
        m.extend_from_slice(&0u32.to_le_bytes()); // pad to 8-byte boundary (odd ndata)
        m
    }

    #[test]
    fn test_io_filter_root_block_roundtrip() {
        // Build a 32-byte FHDB direct block with an 8-byte object, then store it
        // shuffle-"filtered" on disk and confirm the heap decodes it back.
        let block_size = 32usize;
        let heap_offset_of_obj = 21u64; // first byte past the 21-byte FHDB header

        let mut fhdb = vec![0u8; block_size];
        fhdb[0..4].copy_from_slice(b"FHDB");
        fhdb[4] = 0; // version
                     // heap_header_addr (5..13) = 0, block_offset (13..21) = 0
        let obj_pos = heap_offset_of_obj as usize;
        fhdb[obj_pos..obj_pos + 8].copy_from_slice(b"FILTERED");

        // Filter the block on disk with a forward shuffle (elem_size = 2).
        let filtered = forward_shuffle(&fhdb, 2);
        assert_eq!(filtered.len(), block_size);

        // Header: starting_block_size = 32 (the decoded block size),
        // root_block_address = 256, current_rows = 0 (direct root),
        // max_managed = 0 so the io_filter_len byte at base+8 stays 0.
        let mut file = make_minimal_frhp(7, 0, 4, block_size as u64, 65536, 8, 0, 256, 0);
        file.resize(1024, 0);

        // I/O filter block.
        let pipe = shuffle_pipeline_msg(2);
        file[7] = pipe.len() as u8; // io_filter_len (low byte); high byte at [8] = 0
        file[142..150].copy_from_slice(&(filtered.len() as u64).to_le_bytes()); // filtered size
        file[150..154].copy_from_slice(&0u32.to_le_bytes()); // filter mask
        file[154..154 + pipe.len()].copy_from_slice(&pipe);

        // Place the filtered (shuffled) block at address 256.
        file[256..256 + filtered.len()].copy_from_slice(&filtered);

        let heap = FractalHeap::parse(&file, 0, 8).expect("parse filtered heap");
        let obj = heap
            .read_object(heap_offset_of_obj, 8)
            .expect("read object through filter");
        assert_eq!(&obj, b"FILTERED");
    }

    #[test]
    fn test_parse_header_fields() {
        let raw = make_minimal_frhp(7, 256, 4, 512, 65536, 32, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).expect("should parse");
        assert_eq!(heap.heap_id_len(), 7);
        assert_eq!(heap.table_width(), 4);
        assert_eq!(heap.starting_block_size, 512);
        assert_eq!(heap.max_direct_block_size, 65536);
        assert_eq!(heap.max_heap_size_bits, 32);
        assert_eq!(heap.root_block_address, u64::MAX);
    }

    #[test]
    fn test_empty_heap_returns_not_found() {
        // Root address == UNDEF → heap is empty.
        let raw = make_minimal_frhp(7, 256, 4, 512, 65536, 32, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).unwrap();
        assert!(heap.read_object(0, 4).is_err());
    }

    #[test]
    fn test_parse_heap_id_managed() {
        // max_heap_size_bits = 16 → offset_size = 2 bytes
        // max_managed_obj_size = 255 → bits_needed = 8 → length_size = 1 byte
        // heap_id_len = 4 (1 type byte + 2 offset + 1 length)
        let raw = make_minimal_frhp(4, 255, 4, 512, 65536, 16, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).unwrap();

        // Heap ID: type=0, offset=0x0102 (LE), length=42
        let id = [0x00u8, 0x02, 0x01, 0x2a];
        let (offset, length) = heap.parse_heap_id(&id).unwrap();
        assert_eq!(offset, 0x0102);
        assert_eq!(length, 42);
    }

    #[test]
    fn test_parse_heap_id_non_managed_rejected() {
        let raw = make_minimal_frhp(7, 256, 4, 512, 65536, 32, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).unwrap();
        // Bits 4-5 hold the type: 1 = huge.
        let id = [0x10u8, 0, 0, 0, 0, 0, 0];
        assert!(heap.parse_heap_id(&id).is_err());
    }

    #[test]
    fn test_read_object_from_direct_block() {
        // Build a file with an FRHP header and an FHDB direct block.
        // FRHP at offset 0; FHDB at offset 256.
        //
        // size_of_offsets = 8, so block_offset in FHDB is 8 bytes.
        // FHDB header = sig(4) + version(1) + heap_header_addr(8) + block_offset(8) = 21 bytes
        //
        // Heap virtual addresses are measured from the FHDB block base.
        // The 21-byte FHDB header occupies heap addresses 0..20.
        // Usable object storage starts at heap_offset=21.
        let fhdb_address: u64 = 256;
        let heap_offset_of_obj: u64 = 21; // first byte past the FHDB header

        // max_heap_size_bits = 8, current_rows = 0 → root is direct
        let mut file = make_minimal_frhp(7, 256, 4, 512, 65536, 8, 0, fhdb_address, 0);
        file.resize(1024, 0);

        // Build FHDB at offset 256:
        //   sig(4) + version(1) + heap_header_addr(8) + block_offset(soo=8) = 21 bytes header
        let fhdb_base = 256usize;
        file[fhdb_base..fhdb_base + 4].copy_from_slice(b"FHDB");
        file[fhdb_base + 4] = 0; // version
                                 // heap_header_addr (bytes 5..13) = 0 (points back to our FRHP)
        file[fhdb_base + 5..fhdb_base + 13].copy_from_slice(&0u64.to_le_bytes());
        // block_offset = 0 (8 bytes at fhdb_base+13..21)
        file[fhdb_base + 13..fhdb_base + 21].copy_from_slice(&0u64.to_le_bytes());
        // Write known pattern at the first usable position: fhdb_base + 21
        let obj_pos = fhdb_base + heap_offset_of_obj as usize;
        file[obj_pos..obj_pos + 8].copy_from_slice(b"DEADBEEF");

        let heap = FractalHeap::parse(&file, 0, 8).unwrap();
        // heap_offset_of_obj = 21 → object at fhdb_base + 21
        let obj = heap.read_object(heap_offset_of_obj, 8).unwrap();
        assert_eq!(&obj, b"DEADBEEF");
    }

    #[test]
    fn test_num_direct_rows() {
        // starting=512, max_direct=65536 → rows: 512,512,1024,2048,4096,8192,16384,32768,65536 = 9 rows
        let raw = make_minimal_frhp(7, 256, 4, 512, 65536, 32, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).unwrap();
        let ndr = heap.num_direct_rows();
        // Row 0:512, row 1:512, row 2:1024, row 3:2048, row 4:4096,
        // row 5:8192, row 6:16384, row 7:32768, row 8:65536 (=max) → 9 rows
        assert_eq!(ndr, 9);
    }

    #[test]
    fn test_block_size_for_row() {
        let raw = make_minimal_frhp(7, 256, 4, 512, 65536, 32, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).unwrap();
        assert_eq!(heap.block_size_for_row(0), 512);
        assert_eq!(heap.block_size_for_row(1), 512);
        assert_eq!(heap.block_size_for_row(2), 1024);
        assert_eq!(heap.block_size_for_row(3), 2048);
    }

    #[test]
    fn test_compute_indirect_nrows() {
        // starting=512, table_width=2
        // Row 0 covers: 2*512=1024
        // Row 1 covers: 2*512=1024 → cumulative 2048
        // Row 2 covers: 2*1024=2048 → cumulative 4096
        let raw = make_minimal_frhp(7, 256, 2, 512, 65536, 16, 0, u64::MAX, 0);
        let heap = FractalHeap::parse(&raw, 0, 8).unwrap();
        // block_size 1024 → needs 1 row (cumulative after row 0 = 1024 >= 1024)
        assert_eq!(heap.compute_indirect_nrows(1024), 1);
        // block_size 2048 → needs 2 rows (cumulative after row 1 = 2048 >= 2048)
        assert_eq!(heap.compute_indirect_nrows(2048), 2);
        // block_size 3000 → needs 3 rows (cumulative after row 2 = 4096 >= 3000)
        assert_eq!(heap.compute_indirect_nrows(3000), 3);
    }

    #[test]
    fn test_indirect_block_single_level() {
        // Layout (soo=8, bos=soo=8):
        //   FRHP at offset 0   (256+ bytes header)
        //   FHIB at offset 300
        //   FHDB_0_0 at offset 600   (row 0, col 0: heap range 0..512)
        //   FHDB_0_1 at offset 1200  (row 0, col 1: heap range 512..1024)
        //
        // table_width=2, starting_block_size=512, max_direct_block_size=65536
        // size_of_offsets=8, so block_offset in FHIB/FHDB = 8 bytes
        //
        // Target: heap_offset=600, size=4
        //   row=0 (cumulative=0), col=1 (600 >= 512, 600 < 1024)
        //   within_block = 600 - 512 = 88
        //   FHDB at 1200:
        //     heap virtual addresses are from block base → obj_start = 1200 + 88 = 1288
        //   object at 1288

        let tw: u16 = 2;
        let sbs: u64 = 512;
        let max_heap_size_bits: u16 = 16;
        let max_direct_block_size: u64 = 65536;
        let soo: usize = 8; // size_of_offsets

        let obj = [0xDE_u8, 0xAD, 0xBE, 0xEF];

        let fhib_addr: u64 = 300;
        let fhdb_0_0_addr: u64 = 600;
        let fhdb_0_1_addr: u64 = 1200;
        let heap_offset: u64 = 600; // row 0, col 1, within=88

        // Buffer large enough for all structures (1309 + 4 + margin)
        let mut buf = vec![0u8; 2000];

        // FRHP at offset 0
        let frhp = make_minimal_frhp(
            7,                     // heap_id_len
            1000,                  // max_managed_obj_size
            tw,                    // table_width
            sbs,                   // starting_block_size
            max_direct_block_size, // max_direct_block_size
            max_heap_size_bits,    // max_heap_size_bits
            2,                     // root_indirect_rows
            fhib_addr,             // root_block_address
            2,                     // current_rows
        );
        buf[..frhp.len()].copy_from_slice(&frhp);

        // FHIB at offset 300
        // Header: "FHIB"(4) + ver(1) + heap_hdr_addr(soo=8) + block_offset(soo=8) = 21 bytes
        let fhib_base = fhib_addr as usize;
        buf[fhib_base..fhib_base + 4].copy_from_slice(b"FHIB");
        buf[fhib_base + 4] = 0; // version
                                // heap_hdr_addr at fhib_base+5..+13 = 0 (points to FRHP)
                                // block_offset at fhib_base+13..21 = 0 (8 bytes)
        let entries_start = fhib_base + 4 + 1 + soo + 2; // 16-bit heap: 2-byte offset
                                                         // Row 0, col 0: fhdb_0_0_addr
        buf[entries_start..entries_start + soo].copy_from_slice(&fhdb_0_0_addr.to_le_bytes());
        // Row 0, col 1: fhdb_0_1_addr
        buf[entries_start + soo..entries_start + 2 * soo]
            .copy_from_slice(&fhdb_0_1_addr.to_le_bytes());
        // Row 1 entries: u64::MAX (unallocated)
        let undef = u64::MAX.to_le_bytes();
        buf[entries_start + 2 * soo..entries_start + 3 * soo].copy_from_slice(&undef);
        buf[entries_start + 3 * soo..entries_start + 4 * soo].copy_from_slice(&undef);

        // FHDB at fhdb_0_1_addr = 1200
        // Heap virtual addresses are measured from the FHDB block base.
        // within_block = heap_offset - entry_heap_start = 600 - 512 = 88
        // obj_start = fhdb_0_1_addr + within_block = 1200 + 88 = 1288
        let fhdb_base = fhdb_0_1_addr as usize;
        buf[fhdb_base..fhdb_base + 4].copy_from_slice(b"FHDB");
        buf[fhdb_base + 4] = 0; // version
        let obj_pos = fhdb_base + 88; // = 1288
        assert!(obj_pos + 4 <= buf.len(), "buffer too small");
        buf[obj_pos..obj_pos + 4].copy_from_slice(&obj);

        let heap = FractalHeap::parse(&buf, 0, 8).expect("parse FRHP");

        let result = heap
            .read_object(heap_offset, 4)
            .expect("indirect traversal");

        assert_eq!(&result, &obj, "object bytes should match");
    }
}
