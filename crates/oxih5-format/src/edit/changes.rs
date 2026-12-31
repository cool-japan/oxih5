//! Pending changes to a file.

use std::collections::BTreeMap;

use crate::checksum::metadata_checksum;
use oxih5_core::OxiH5Error;

const PAGE: usize = 4096;
/// New blocks are kept in larger pages, as they are written completely.
const NEW_PAGE: usize = 1 << 16;

/// New blocks at the end of a file and changed bytes within it, visible to
/// [`Changes::read`] but not written anywhere yet.
pub struct Changes<'a> {
    file: &'a [u8],
    /// Where the new blocks begin.
    start: u64,
    /// Bytes of the new blocks.
    added: u64,
    /// Pages of the new blocks, by number. A page that is not here is zero, so
    /// that a block with room for a huge dataset takes no memory.
    new_pages: BTreeMap<u64, Vec<u8>>,
    /// Changed pages of the existing part, by number.
    pages: BTreeMap<usize, Vec<u8>>,
    /// Blocks that end in a checksum still to be computed: address to length.
    unsealed: BTreeMap<u64, usize>,
}

/// What [`Changes::finish`] returns: the bytes to write, in this order.
#[derive(Debug)]
pub struct FileChanges {
    /// Address of the new blocks.
    pub start: u64,
    /// Bytes of the new blocks.
    pub len: u64,
    /// Contents of the new blocks by address, in ascending order; all other
    /// bytes of them are zero. Nothing in the file refers to them yet.
    pub added: Vec<(u64, Vec<u8>)>,
    /// Ranges of the existing part to overwrite, by address.
    pub overwritten: Vec<(u64, Vec<u8>)>,
}

impl FileChanges {
    /// The first address after the new blocks.
    pub fn end(&self) -> u64 {
        self.start + self.len
    }

    /// The new blocks in one piece.
    #[cfg(test)]
    pub(crate) fn new_blocks(&self) -> Vec<u8> {
        let mut out = vec![0; self.len as usize];
        for (address, bytes) in &self.added {
            let at = (address - self.start) as usize;
            out[at..at + bytes.len()].copy_from_slice(bytes);
        }
        out
    }
}

fn outside(address: u64, len: usize) -> OxiH5Error {
    OxiH5Error::Format(format!("{len} bytes at {address:#x} are outside the file"))
}

impl<'a> Changes<'a> {
    /// No changes to `file`, whose allocated part ends at `end`.
    pub fn new(file: &'a [u8], end: u64) -> Self {
        Self {
            file,
            start: end.max(file.len() as u64).next_multiple_of(8),
            added: 0,
            new_pages: BTreeMap::new(),
            pages: BTreeMap::new(),
            unsealed: BTreeMap::new(),
        }
    }

    /// The file without the changes.
    pub fn original(&self) -> &'a [u8] {
        self.file
    }

    /// Reserve `len` zero bytes at a multiple of eight and return their address.
    /// They take memory, and room on a disk that can leave gaps, only where
    /// something is written.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the file would become larger than files can
    /// be.
    pub fn allocate(&mut self, len: usize) -> Result<u64, OxiH5Error> {
        let at = self.added.next_multiple_of(8);
        self.added = at
            .checked_add(len as u64)
            .filter(|&end| self.start.saturating_add(end) <= i64::MAX as u64)
            .ok_or_else(|| {
                OxiH5Error::Format(format!("a block of {len} bytes is too large for a file"))
            })?;
        Ok(self.start + at)
    }

    /// Pages of the new part that have some of `len` bytes from `at` on: number
    /// of the page, where in it, and where in these bytes.
    fn new_ranges(
        at: u64,
        len: usize,
    ) -> impl Iterator<Item = (u64, std::ops::Range<usize>, std::ops::Range<usize>)> {
        let mut done = 0;
        std::iter::from_fn(move || {
            if done == len {
                return None;
            }
            let place = at + done as u64;
            let from = (place % NEW_PAGE as u64) as usize;
            let count = (NEW_PAGE - from).min(len - done);
            let range = done..done + count;
            done += count;
            Some((place / NEW_PAGE as u64, from..from + count, range))
        })
    }

    /// Position in the new part of `len` bytes at `address`, `None` when they
    /// are in the old one.
    fn in_new_part(&self, address: u64, len: usize) -> Result<Option<u64>, OxiH5Error> {
        let Some(at) = address.checked_sub(self.start) else {
            return Ok(None);
        };
        match at.checked_add(len as u64) {
            Some(end) if end <= self.added => Ok(Some(at)),
            _ => Err(outside(address, len)),
        }
    }

    /// Add a new block with this content and return its address.
    ///
    /// # Errors
    ///
    /// When the memory cannot be allocated.
    pub fn append(&mut self, bytes: &[u8]) -> Result<u64, OxiH5Error> {
        let address = self.allocate(bytes.len())?;
        self.write(address, bytes)?;
        Ok(address)
    }

    /// `len` bytes at `address` with all changes applied, except for checksums.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the range is not in the file.
    pub fn read(&self, address: u64, len: usize) -> Result<Vec<u8>, OxiH5Error> {
        let bad = || outside(address, len);
        if let Some(at) = self.in_new_part(address, len)? {
            let mut out = crate::limits::alloc_filled(len, None, None)?;
            for (number, inside, range) in Self::new_ranges(at, len) {
                if let Some(page) = self.new_pages.get(&number) {
                    out[range].copy_from_slice(&page[inside]);
                }
            }
            return Ok(out);
        }
        let at = usize::try_from(address).map_err(|_| bad())?;
        let end = at.checked_add(len).ok_or_else(bad)?;
        let mut out = self.file.get(at..end).ok_or_else(bad)?.to_vec();
        for (number, page) in self.pages.range(at / PAGE..end.div_ceil(PAGE)) {
            let first = number * PAGE;
            let from = first.max(at);
            let to = (first + page.len()).min(end);
            out[from - at..to - at].copy_from_slice(&page[from - first..to - first]);
        }
        Ok(out)
    }

    /// Overwrite the bytes at `address`.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the range is not in the file.
    pub fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), OxiH5Error> {
        let bad = || outside(address, bytes.len());
        if let Some(at) = self.in_new_part(address, bytes.len())? {
            for (number, inside, range) in Self::new_ranges(at, bytes.len()) {
                let page = self
                    .new_pages
                    .entry(number)
                    .or_insert_with(|| vec![0; NEW_PAGE]);
                page[inside].copy_from_slice(&bytes[range]);
            }
            return Ok(());
        }
        let at = usize::try_from(address).map_err(|_| bad())?;
        let end = at.checked_add(bytes.len()).ok_or_else(bad)?;
        let file = self.file;
        if end > file.len() {
            return Err(bad());
        }
        for number in at / PAGE..end.div_ceil(PAGE) {
            let first = number * PAGE;
            let page = self
                .pages
                .entry(number)
                .or_insert_with(|| file[first..(first + PAGE).min(file.len())].to_vec());
            let from = first.max(at);
            let to = (first + page.len()).min(end);
            page[from - first..to - first].copy_from_slice(&bytes[from - at..to - at]);
        }
        Ok(())
    }

    /// The little-endian number at `address`.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the range is not in the file.
    pub fn read_u64(&self, address: u64) -> Result<u64, OxiH5Error> {
        Ok(self
            .read(address, 8)?
            .iter()
            .rev()
            .fold(0, |acc, &b| (acc << 8) | u64::from(b)))
    }

    /// Declare that the last four of the `len` bytes at `address` are the
    /// checksum of those before; it is computed in the end.
    pub fn seal(&mut self, address: u64, len: usize) {
        self.unsealed.insert(address, len);
    }

    /// Compute the checksums and return what is to be written.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when a sealed block is not in the file.
    pub fn finish(mut self) -> Result<FileChanges, OxiH5Error> {
        for (address, len) in std::mem::take(&mut self.unsealed) {
            let body = len
                .checked_sub(4)
                .ok_or_else(|| OxiH5Error::Format(format!("a sealed block of {len} bytes")))?;
            let sum = metadata_checksum(&self.read(address, body)?);
            self.write(address + body as u64, &sum.to_le_bytes())?;
        }
        let mut overwritten: Vec<(u64, Vec<u8>)> = Vec::new();
        for (number, page) in &self.pages {
            let first = number * PAGE;
            let old = &self.file[first..first + page.len()];
            let differs = |i: &usize| old[*i] != page[*i];
            if let Some(from) = (0..page.len()).find(differs) {
                let to = (0..page.len()).rev().find(differs).unwrap_or(from) + 1;
                overwritten.push(((first + from) as u64, page[from..to].to_vec()));
            }
        }
        let added = std::mem::take(&mut self.new_pages)
            .into_iter()
            .map(|(number, mut page)| {
                let at = number * NEW_PAGE as u64;
                let left = usize::try_from(self.added - at).unwrap_or(usize::MAX);
                page.truncate(left);
                (self.start + at, page)
            })
            .collect();
        Ok(FileChanges {
            start: self.start,
            len: self.added,
            added,
            overwritten,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_are_visible_and_minimal() {
        let file: Vec<u8> = (0..10_001u32).map(|i| i as u8).collect();
        let mut c = Changes::new(&file, 9_000);
        c.write(4094, &[1, 2, 3, 4]).expect("write");
        assert_eq!(c.read(4093, 6).expect("read"), [253, 1, 2, 3, 4, 2]);
        let first = c.append(&[9; 3]).expect("append");
        let second = c.append(&[8; 12]).expect("append");
        assert_eq!((first, second), (10_008, 10_016));
        c.seal(second, 12);
        assert!(c.write(10_000, &[0, 0]).is_err());
        assert!(c.read(10_028, 1).is_err());

        let done = c.finish().expect("finish");
        assert_eq!(done.end(), 10_028);
        let added = done.new_blocks();
        assert_eq!(added[..11], [9, 9, 9, 0, 0, 0, 0, 0, 8, 8, 8]);
        let sum = metadata_checksum(&[8; 8]).to_le_bytes();
        assert_eq!(added[16..], sum);
        assert_eq!(done.overwritten, [(4094, vec![1, 2]), (4096, vec![3, 4])]);
    }

    /// A block for the chunk addresses of a large dataset has room for all, but
    /// only a few are ever written.
    #[test]
    fn untouched_parts_of_new_blocks_take_no_memory() {
        let file = [7u8; 100];
        let mut c = Changes::new(&file, 100);
        let huge = c.allocate(1 << 40).expect("allocate");
        let after = c.append(&[1, 2]).expect("append");
        assert_eq!((huge, after), (104, 104 + (1 << 40)));
        let across = huge + (1 << 39) - 3;
        c.write(across, &[5; 6]).expect("write");
        assert_eq!(
            c.read(across - 1, 8).expect("read"),
            [0, 5, 5, 5, 5, 5, 5, 0]
        );
        assert!(c.read(after, 3).is_err());
        assert!(c.allocate(usize::MAX).is_err());
        assert_eq!(c.read(after, 2).expect("read"), [1, 2]);

        let done = c.finish().expect("finish");
        assert_eq!(done.end(), after + 2);
        let written: usize = done.added.iter().map(|(_, b)| b.len()).sum();
        assert!(written <= 3 * NEW_PAGE, "{written}");
        let (last, bytes) = done.added.last().expect("pages");
        assert_eq!(last + bytes.len() as u64, done.end());
    }
}
