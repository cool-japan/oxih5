//! Where the writer puts its bytes.

use std::ops::{Index, IndexMut, Range};

/// Bytes that are written at file addresses.
///
/// A new file is a plain buffer, whose positions are the addresses. What is
/// added to an existing file is an [`Image`], which begins somewhere else.
/// Everything that emits a structure takes either.
pub(super) trait Buf:
    IndexMut<Range<usize>, Output = [u8]> + IndexMut<usize, Output = u8>
{
}

impl<T> Buf for T where
    T: IndexMut<Range<usize>, Output = [u8]> + IndexMut<usize, Output = u8> + ?Sized
{
}

/// A part of a file that begins at the address `start`.
pub(super) struct Image {
    start: usize,
    bytes: Vec<u8>,
}

impl Image {
    /// Zeros from the address `start` to `end`.
    pub(super) fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            bytes: vec![0; end - start],
        }
    }

    /// The address behind the last byte.
    pub(super) fn end(&self) -> usize {
        self.start + self.bytes.len()
    }

    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl Index<Range<usize>> for Image {
    type Output = [u8];

    fn index(&self, at: Range<usize>) -> &[u8] {
        &self.bytes[at.start - self.start..at.end - self.start]
    }
}

impl IndexMut<Range<usize>> for Image {
    fn index_mut(&mut self, at: Range<usize>) -> &mut [u8] {
        &mut self.bytes[at.start - self.start..at.end - self.start]
    }
}

impl Index<usize> for Image {
    type Output = u8;

    fn index(&self, at: usize) -> &u8 {
        &self.bytes[at - self.start]
    }
}

impl IndexMut<usize> for Image {
    fn index_mut(&mut self, at: usize) -> &mut u8 {
        &mut self.bytes[at - self.start]
    }
}
