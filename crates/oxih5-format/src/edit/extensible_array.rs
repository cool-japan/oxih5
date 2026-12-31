//! Setting the elements of an extensible array.

use super::changes::Changes;
use super::fixed_array::{empty_elements, MAX_FILL};
use super::UNDEFINED;
use crate::ea_index::header::{EaHeader, SuperBlockInfo, EA_HEADER_LEN};
use oxih5_core::OxiH5Error;

const BLOCK_PREFIX: u64 = 14;

/// Offsets of the counters in the header.
const SUPER_BLOCKS: u64 = 12;
const SUPER_BLOCK_BYTES: u64 = 20;
const DATA_BLOCKS: u64 = 28;
const DATA_BLOCK_BYTES: u64 = 36;
const HIGHEST_SET: u64 = 44;
const ELEMENTS: u64 = 52;
const INDEX_BLOCK: u64 = 60;

pub(super) struct ExtensibleArray {
    header: EaHeader,
    client: u8,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("extensible array: {what}"))
}

fn size(len: u64) -> Result<usize, OxiH5Error> {
    usize::try_from(len).map_err(|_| bad("block too large"))
}

impl ExtensibleArray {
    /// Create an empty array. `params` are the five numbers of the data layout
    /// message: element count bits, elements in the index block, least data
    /// block pointers, least data block elements, page bits.
    pub(super) fn create(
        changes: &mut Changes<'_>,
        client: u8,
        element_size: usize,
        params: [u8; 5],
    ) -> Result<Self, OxiH5Error> {
        let [bits, in_index, pointers, elements, page_bits] = params;
        let element_size = u8::try_from(element_size).map_err(|_| bad("element too large"))?;
        let mut header = Vec::with_capacity(EA_HEADER_LEN);
        header.extend_from_slice(b"EAHD");
        header.extend_from_slice(&[0, client, element_size]);
        header.extend_from_slice(&[bits, in_index, elements, pointers, page_bits]);
        header.resize(INDEX_BLOCK as usize, 0);
        header.extend_from_slice(&UNDEFINED.to_le_bytes());
        header.resize(EA_HEADER_LEN, 0);
        let address = changes.append(&header)?;
        changes.seal(address, EA_HEADER_LEN);
        Self::open(changes, address)
    }

    /// Open the array whose header is at `address`.
    pub(super) fn open(changes: &Changes<'_>, address: u64) -> Result<Self, OxiH5Error> {
        let bytes = changes.read(address, EA_HEADER_LEN)?;
        let mut header = EaHeader::parse_bytes(&bytes, address)?;
        header.header_address = address;
        Ok(Self {
            client: bytes[5],
            header,
        })
    }

    pub(super) fn address(&self) -> u64 {
        self.header.header_address
    }

    pub(super) fn element_size(&self) -> usize {
        self.header.element_size
    }

    fn add(&self, changes: &mut Changes<'_>, counter: u64, n: u64) -> Result<(), OxiH5Error> {
        let at = self.address() + counter;
        let sum = changes.read_u64(at)?.saturating_add(n);
        changes.write(at, &sum.to_le_bytes())?;
        changes.seal(self.address(), EA_HEADER_LEN);
        Ok(())
    }

    /// Start a block: signature, version, client, address of the header.
    fn new_block(
        &self,
        changes: &mut Changes<'_>,
        signature: &[u8; 4],
        len: u64,
    ) -> Result<u64, OxiH5Error> {
        let address = changes.allocate(size(len)?)?;
        let mut prefix = signature.to_vec();
        prefix.extend_from_slice(&[0, self.client]);
        prefix.extend_from_slice(&self.address().to_le_bytes());
        changes.write(address, &prefix)?;
        Ok(address)
    }

    fn index_block_len(&self) -> u64 {
        let h = &self.header;
        let pointers = (h.ndblk_addrs + h.nsblk_addrs) as u64;
        BLOCK_PREFIX + h.idx_blk_elmts * h.element_size as u64 + pointers * 8 + 4
    }

    fn create_index_block(&mut self, changes: &mut Changes<'_>) -> Result<(), OxiH5Error> {
        let len = self.index_block_len();
        let block = self.new_block(changes, b"EAIB", len)?;
        let h = &self.header;
        let elements = empty_elements(h.idx_blk_elmts, h.element_size)?;
        changes.write(block + BLOCK_PREFIX, &elements)?;
        let pointers = vec![0xFF; (h.ndblk_addrs + h.nsblk_addrs) * 8];
        changes.write(block + BLOCK_PREFIX + elements.len() as u64, &pointers)?;
        changes.seal(block, size(len)?);
        changes.write(self.address() + INDEX_BLOCK, &block.to_le_bytes())?;
        self.add(changes, ELEMENTS, self.header.idx_blk_elmts)?;
        self.header.index_block_address = block;
        Ok(())
    }

    /// Bytes of a data block up to and including its own checksum, and of all.
    fn data_block_len(&self, elements: u64) -> (u64, u64) {
        let head = BLOCK_PREFIX + self.header.arr_off_size as u64 + 4;
        let bytes = elements * self.header.element_size as u64;
        match self.header.dblk_npages(elements) {
            None => (head + bytes, head + bytes),
            Some(pages) => (head, head + bytes + pages * 4),
        }
    }

    fn create_data_block(
        &self,
        changes: &mut Changes<'_>,
        elements: u64,
        offset: u64,
    ) -> Result<u64, OxiH5Error> {
        let (sealed, all) = self.data_block_len(elements);
        let block = self.new_block(changes, b"EADB", all)?;
        let width = self.header.arr_off_size;
        changes.write(block + BLOCK_PREFIX, &offset.to_le_bytes()[..width])?;
        if self.header.dblk_npages(elements).is_none() {
            let empty = empty_elements(elements, self.header.element_size)?;
            changes.write(block + BLOCK_PREFIX + width as u64, &empty)?;
        }
        changes.seal(block, size(sealed)?);
        self.add(changes, DATA_BLOCKS, 1)?;
        self.add(changes, DATA_BLOCK_BYTES, all)?;
        self.add(changes, ELEMENTS, elements)?;
        Ok(block)
    }

    /// Bytes of the page bitmaps of a super block, and of all of it.
    fn super_block_len(&self, info: &SuperBlockInfo) -> (u64, u64) {
        let pages = self.header.dblk_npages(info.dblk_nelmts).unwrap_or(0);
        let bitmap = info.ndblks * pages.div_ceil(8);
        let head = BLOCK_PREFIX + self.header.arr_off_size as u64;
        (bitmap, head + bitmap + info.ndblks * 8 + 4)
    }

    fn create_super_block(
        &self,
        changes: &mut Changes<'_>,
        info: &SuperBlockInfo,
    ) -> Result<u64, OxiH5Error> {
        let (bitmap, len) = self.super_block_len(info);
        let block = self.new_block(changes, b"EASB", len)?;
        let width = self.header.arr_off_size;
        changes.write(block + BLOCK_PREFIX, &info.start_idx.to_le_bytes()[..width])?;
        let pointers = block + BLOCK_PREFIX + width as u64 + bitmap;
        let empty = crate::limits::byte_len(&[info.ndblks], 8)?;
        crate::limits::check(empty, Some(MAX_FILL))?;
        changes.write(pointers, &vec![0xFF; empty])?;
        changes.seal(block, size(len)?);
        self.add(changes, SUPER_BLOCKS, 1)?;
        self.add(changes, SUPER_BLOCK_BYTES, len)?;
        Ok(block)
    }

    /// Set element `index`.
    pub(super) fn set(
        &mut self,
        changes: &mut Changes<'_>,
        index: u64,
        element: &[u8],
    ) -> Result<(), OxiH5Error> {
        if element.len() != self.header.element_size {
            return Err(bad(format!("an element of {} bytes", element.len())));
        }
        if self.header.index_block_address == UNDEFINED {
            self.create_index_block(changes)?;
        }
        self.place(changes, index, element)?;
        let highest = self.address() + HIGHEST_SET;
        if changes.read_u64(highest)? <= index {
            changes.write(highest, &(index + 1).to_le_bytes())?;
            changes.seal(self.address(), EA_HEADER_LEN);
        }
        Ok(())
    }

    fn place(
        &self,
        changes: &mut Changes<'_>,
        index: u64,
        element: &[u8],
    ) -> Result<(), OxiH5Error> {
        let h = &self.header;
        let element_size = h.element_size as u64;
        let index_block = h.index_block_address;
        let index_len = size(self.index_block_len())?;
        let Some(rest) = index.checked_sub(h.idx_blk_elmts) else {
            changes.write(index_block + BLOCK_PREFIX + index * element_size, element)?;
            changes.seal(index_block, index_len);
            return Ok(());
        };
        let u = h
            .sblks
            .partition_point(|s| s.start_idx <= rest)
            .checked_sub(1)
            .ok_or_else(|| bad("no blocks"))?;
        let info = *h.super_block(u)?;
        let block_number = (rest - info.start_idx) / info.dblk_nelmts;
        let in_block = (rest - info.start_idx) % info.dblk_nelmts;
        if block_number >= info.ndblks {
            return Err(bad(format!("element {index} is beyond its capacity")));
        }
        let pointers = index_block + BLOCK_PREFIX + h.idx_blk_elmts * element_size;
        let width = h.arr_off_size as u64;

        // Where the address of the data block is, and in what sealed block.
        let (pointer, owner, owner_len, offset) = if u < h.iblk_nsblks {
            // libhdf5 counts the data blocks of all super blocks here.
            let number = info.start_dblk + block_number;
            let offset = info.start_idx + number * info.dblk_nelmts;
            (pointers + number * 8, index_block, index_len, offset)
        } else {
            let slot = pointers + (h.ndblk_addrs + u - h.iblk_nsblks) as u64 * 8;
            let mut super_block = changes.read_u64(slot)?;
            if super_block == UNDEFINED {
                super_block = self.create_super_block(changes, &info)?;
                changes.write(slot, &super_block.to_le_bytes())?;
                changes.seal(index_block, index_len);
            }
            let (bitmap, len) = self.super_block_len(&info);
            let first = super_block + BLOCK_PREFIX + width + bitmap;
            let offset = info.start_idx + block_number * info.dblk_nelmts;
            (first + block_number * 8, super_block, size(len)?, offset)
        };
        let mut block = changes.read_u64(pointer)?;
        if block == UNDEFINED {
            block = self.create_data_block(changes, info.dblk_nelmts, offset)?;
            changes.write(pointer, &block.to_le_bytes())?;
            changes.seal(owner, owner_len);
        }

        let sealed = self.data_block_len(info.dblk_nelmts).0;
        let Some(pages) = h.dblk_npages(info.dblk_nelmts) else {
            let at = block + BLOCK_PREFIX + width + in_block * element_size;
            changes.write(at, element)?;
            changes.seal(block, size(sealed)?);
            return Ok(());
        };
        if u < h.iblk_nsblks {
            return Err(OxiH5Error::NotImplemented(
                "extensible array: pages in a data block of the index block".into(),
            ));
        }
        let page = in_block / h.dblk_page_nelmts;
        let page_at = block + sealed + page * (h.dblk_page_nelmts * element_size + 4);
        let bit_number = block_number * pages + page;
        let bits_at = owner + BLOCK_PREFIX + width + bit_number / 8;
        let bits = changes.read(bits_at, 1)?[0];
        let bit = 0x80 >> (bit_number % 8);
        if bits & bit == 0 {
            let empty = empty_elements(h.dblk_page_nelmts, h.element_size)?;
            changes.write(page_at, &empty)?;
            changes.write(bits_at, &[bits | bit])?;
            changes.seal(owner, owner_len);
        }
        let at = page_at + in_block % h.dblk_page_nelmts * element_size;
        changes.write(at, element)?;
        changes.seal(page_at, size(h.dblk_page_nelmts * element_size + 4)?);
        Ok(())
    }
}
