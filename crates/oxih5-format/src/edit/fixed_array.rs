//! Setting the elements of a fixed array.

use super::changes::Changes;
use super::UNDEFINED;
use oxih5_core::OxiH5Error;

const HEADER: usize = 28;
const BLOCK_PREFIX: u64 = 14;

pub(super) struct FixedArray {
    address: u64,
    client: u8,
    element_size: usize,
    page_bits: u8,
    count: u64,
    block: u64,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("fixed array: {what}"))
}

/// The most bytes of an index block that are filled at once. libhdf5 divides
/// larger blocks into pages of 1024 elements; only a damaged file has others.
pub(super) const MAX_FILL: usize = 1 << 26;

/// `count` elements that say "no chunk": an undefined address, then zeros.
pub(super) fn empty_elements(count: u64, element_size: usize) -> Result<Vec<u8>, OxiH5Error> {
    let mut element = vec![0u8; element_size];
    if let Some(address) = element.get_mut(..8) {
        address.fill(0xFF);
    }
    let len = crate::limits::byte_len(&[count], element_size)?;
    crate::limits::alloc_filled(len, Some(&element), Some(MAX_FILL))
}

impl FixedArray {
    /// Create an array of `count` elements.
    pub(super) fn create(
        changes: &mut Changes<'_>,
        client: u8,
        element_size: usize,
        page_bits: u8,
        count: u64,
    ) -> Result<Self, OxiH5Error> {
        let size = u8::try_from(element_size).map_err(|_| bad("element too large"))?;
        let mut header = Vec::with_capacity(HEADER);
        header.extend_from_slice(b"FAHD");
        header.extend_from_slice(&[0, client, size, page_bits]);
        header.extend_from_slice(&count.to_le_bytes());
        header.extend_from_slice(&UNDEFINED.to_le_bytes());
        header.resize(HEADER, 0);
        let address = changes.append(&header)?;
        changes.seal(address, HEADER);
        Self::open(changes, address)
    }

    /// Open the array whose header is at `address`.
    pub(super) fn open(changes: &Changes<'_>, address: u64) -> Result<Self, OxiH5Error> {
        let header = changes.read(address, HEADER)?;
        if &header[..4] != b"FAHD" || header[4] != 0 || header[6] < 8 || header[7] > 32 {
            return Err(bad(format!("bad header {:?}", &header[..8])));
        }
        Ok(Self {
            address,
            client: header[5],
            element_size: usize::from(header[6]),
            page_bits: header[7],
            count: changes.read_u64(address + 8)?,
            block: changes.read_u64(address + 16)?,
        })
    }

    pub(super) fn address(&self) -> u64 {
        self.address
    }

    pub(super) fn element_size(&self) -> usize {
        self.element_size
    }

    fn page(&self) -> u64 {
        1 << self.page_bits
    }

    fn pages(&self) -> u64 {
        if self.count > self.page() {
            self.count.div_ceil(self.page())
        } else {
            0
        }
    }

    /// Bytes of the data block up to and including its own checksum, and of all.
    fn block_len(&self) -> Result<(u64, u64), OxiH5Error> {
        let pages = self.pages();
        let elements = crate::limits::byte_len(&[self.count], self.element_size)? as u64;
        let head = BLOCK_PREFIX + pages.div_ceil(8) + 4;
        Ok(if pages == 0 {
            (head + elements, head + elements)
        } else {
            (head, head + elements + pages * 4)
        })
    }

    fn create_block(&mut self, changes: &mut Changes<'_>) -> Result<(), OxiH5Error> {
        let (sealed, all) = self.block_len()?;
        let all = usize::try_from(all).map_err(|_| bad("too large"))?;
        let block = changes.allocate(all)?;
        let mut prefix = Vec::with_capacity(BLOCK_PREFIX as usize);
        prefix.extend_from_slice(b"FADB");
        prefix.extend_from_slice(&[0, self.client]);
        prefix.extend_from_slice(&self.address.to_le_bytes());
        changes.write(block, &prefix)?;
        if self.pages() == 0 {
            let empty = empty_elements(self.count, self.element_size)?;
            changes.write(block + BLOCK_PREFIX, &empty)?;
        }
        changes.seal(block, sealed as usize);
        changes.write(self.address + 16, &block.to_le_bytes())?;
        changes.seal(self.address, HEADER);
        self.block = block;
        Ok(())
    }

    /// Set element `index`.
    pub(super) fn set(
        &mut self,
        changes: &mut Changes<'_>,
        index: u64,
        element: &[u8],
    ) -> Result<(), OxiH5Error> {
        if index >= self.count || element.len() != self.element_size {
            return Err(bad(format!(
                "element {index} of {} bytes in an array of {} with {}",
                element.len(),
                self.count,
                self.element_size
            )));
        }
        if self.block == UNDEFINED {
            self.create_block(changes)?;
        }
        let size = self.element_size as u64;
        let sealed = self.block_len()?.0;
        if self.pages() == 0 {
            changes.write(self.block + BLOCK_PREFIX + index * size, element)?;
            changes.seal(self.block, sealed as usize);
            return Ok(());
        }
        let page = index / self.page();
        let page_at = self.block + sealed + page * (self.page() * size + 4);
        let in_page = self.page().min(self.count - page * self.page());
        let bits_at = self.block + BLOCK_PREFIX + page / 8;
        let bits = changes.read(bits_at, 1)?[0];
        let bit = 0x80 >> (page % 8);
        if bits & bit == 0 {
            changes.write(page_at, &empty_elements(in_page, self.element_size)?)?;
            changes.write(bits_at, &[bits | bit])?;
            changes.seal(self.block, sealed as usize);
        }
        changes.write(page_at + index % self.page() * size, element)?;
        changes.seal(page_at, (in_page * size + 4) as usize);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_of_absurd_size_is_not_filled() {
        let file = [0; 64];
        for (page_bits, count) in [(32, 1 << 40), (30, 1 << 30)] {
            let mut changes = Changes::new(&file, 64);
            let array = FixedArray::create(&mut changes, 0, 8, page_bits, count);
            let set = array.expect("header").set(&mut changes, 5, &[0; 8]);
            assert!(set.is_err(), "{page_bits}");
        }
        let mut changes = Changes::new(&file, 64);
        let mut array = FixedArray::create(&mut changes, 0, 8, 10, 1 << 40).expect("header");
        array.set(&mut changes, 1 << 39, &[1; 8]).expect("set");
        let size = changes.finish().expect("finish");
        let written: usize = size.added.iter().map(|(_, page)| page.len()).sum();
        assert!(written < 1 << 20, "{written}");
    }
}
