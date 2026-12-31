//! Virtual Dataset (VDS) global-heap mapping block parsing.
//!
//! A dataset stored with layout class 3 ("virtual") does not hold any raw data
//! of its own.  Instead its data layout message carries a global-heap object ID
//! (`collection address` + `object index`) that points at a serialized *mapping
//! block* in the file's global heap.  That block describes, for each source
//! dataset, which region of the source maps onto which region of the virtual
//! dataset's dataspace.
//!
//! On-disk layout of the mapping block (HDF5 file-format spec §IV.A.2.q,
//! "Virtual Dataset Global Heap Block"):
//!
//! ```text
//!   Version              : 1 byte  (== 0)
//!   Number of Entries    : `size_of_lengths` bytes (usually 8, LE)
//!   Entry 0 .. N-1:
//!       Source Filename  : NUL-terminated string
//!       Source Dataset   : NUL-terminated string
//!       Source Selection : dataspace selection (see below)
//!       Virtual Selection: dataspace selection
//!   Checksum             : 4 bytes (Jenkins lookup3 over the block; not verified here)
//! ```
//!
//! Dataspace selection encoding (the `Selection Type` field, first 4 bytes LE):
//!
//! * `0` = none        (empty selection)
//! * `1` = points      (explicit point list; versions 1 and 2)
//! * `2` = hyperslab   (versions 1 to 3, regular or a list of blocks)
//! * `3` = all         (the entire dataspace)

use crate::hyperslab::{DimSelection, Hyperslab};
use oxih5_core::OxiH5Error;

/// A parsed dataspace selection as it appears inside a VDS mapping entry.
#[derive(Debug, Clone, PartialEq)]
pub enum VdsSelection {
    /// `H5S_SEL_NONE` — selects nothing.
    None,
    /// `H5S_SEL_ALL` — selects the entire dataspace.  The concrete extent is
    /// only known once the corresponding dataset's dataspace is available.
    All,
    /// `H5S_SEL_HYPERSLABS` — a regular hyperslab, one [`DimSelection`] per rank.
    /// A count or block of [`UNLIMITED`] goes on for as long as the data does.
    Hyperslab(Hyperslab),
    /// `H5S_SEL_HYPERSLABS` that is not regular: disjoint blocks, each with its
    /// first and last coordinates.
    Blocks(Vec<(Vec<u64>, Vec<u64>)>),
    /// `H5S_SEL_POINTS` — single elements, in the order in which they were
    /// selected.
    Points(Vec<Vec<u64>>),
}

/// A count, block size or dimension without an end.
pub const UNLIMITED: u64 = u64::MAX;

impl VdsSelection {
    /// The dimension without an end and the selection there, if there is one.
    pub fn unlimited(&self) -> Option<(usize, &DimSelection)> {
        let Self::Hyperslab(h) = self else {
            return None;
        };
        h.dims
            .iter()
            .enumerate()
            .find(|(_, d)| d.count == UNLIMITED || d.block == UNLIMITED)
    }

    /// The selection within an extent of `size` in its unlimited dimension.
    /// Any other selection stays as it is.
    ///
    /// The last block can be cut off by the end; then the result is a list of
    /// blocks.
    pub fn clipped(&self, size: u64) -> Self {
        let (Some((at, d)), Self::Hyperslab(h)) = (self.unlimited(), self) else {
            return self.clone();
        };
        if size <= d.start {
            return Self::None;
        }
        let len = size - d.start;
        let mut dims = h.dims.clone();
        if d.block == UNLIMITED || d.block >= d.stride {
            dims[at] = DimSelection {
                start: d.start,
                stride: 1,
                count: 1,
                block: len,
            };
            return Self::Hyperslab(Hyperslab { dims });
        }
        dims[at].count = len.div_ceil(d.stride);
        let last = len - (dims[at].count - 1) * d.stride;
        if last >= d.block {
            return Self::Hyperslab(Hyperslab { dims });
        }
        let mut rest = dims.clone();
        rest[at] = DimSelection {
            start: d.start + (dims[at].count - 1) * d.stride,
            stride: 1,
            count: 1,
            block: last,
        };
        dims[at].count -= 1;
        let blocks = [dims, rest].iter().flat_map(|d| grid_blocks(d)).collect();
        Self::Blocks(blocks)
    }

    /// The end in each dimension of what is selected, `None` for a selection
    /// that has no coordinates of its own or no end.
    pub fn bounds(&self) -> Option<Vec<u64>> {
        fn largest<'a>(all: impl Iterator<Item = &'a Vec<u64>>) -> Option<Vec<u64>> {
            all.cloned()
                .reduce(|a, b| a.iter().zip(&b).map(|(x, y)| *x.max(y)).collect())
                .map(|v| v.into_iter().map(|x| x.saturating_add(1)).collect())
        }
        match self {
            Self::None | Self::All => None,
            Self::Hyperslab(_) if self.unlimited().is_some() => None,
            Self::Hyperslab(h) => h.dims.iter().map(dim_end).collect(),
            Self::Blocks(b) => largest(b.iter().map(|(_, last)| last)),
            Self::Points(p) => largest(p.iter()),
        }
    }
}

/// Where the selection in one dimension ends, `None` when that overflows.
fn dim_end(d: &DimSelection) -> Option<u64> {
    if d.count == 0 || d.block == 0 {
        return Some(0);
    }
    (d.count - 1)
        .checked_mul(d.stride)?
        .checked_add(d.start)?
        .checked_add(d.block)
}

/// The blocks of a regular selection, first and last coordinates of each.
pub(crate) fn grid_blocks(dims: &[DimSelection]) -> Vec<(Vec<u64>, Vec<u64>)> {
    let mut blocks = vec![(Vec::new(), Vec::new())];
    for d in dims {
        blocks = blocks
            .iter()
            .flat_map(|(first, last)| {
                (0..d.count).map(move |k| {
                    let start = d.start + k * d.stride;
                    let mut block = (first.clone(), last.clone());
                    block.0.push(start);
                    block.1.push(start + d.block.saturating_sub(1));
                    block
                })
            })
            .collect();
    }
    blocks
}

/// How many positions of the unlimited dimension a selection has when its data
/// ends at `size`.
pub fn unlimited_len(d: &DimSelection, size: u64) -> u64 {
    let Some(len) = size.checked_sub(d.start) else {
        return 0;
    };
    if d.block == UNLIMITED || d.block >= d.stride {
        len
    } else {
        len / d.stride * d.block + (len % d.stride).min(d.block)
    }
}

/// The size at which an unlimited dimension has room for `len` positions of a
/// selection; the inverse of [`unlimited_len`].
pub fn unlimited_extent(d: &DimSelection, len: u64) -> u64 {
    let used = if len == 0 {
        return 0;
    } else if d.block == UNLIMITED || d.block >= d.stride {
        len
    } else {
        let (count, rest) = (len.div_ceil(d.block) - 1, (len - 1) % d.block + 1);
        count.saturating_mul(d.stride).saturating_add(rest)
    };
    d.start.saturating_add(used)
}

/// A single VDS mapping entry: one source region → one virtual region.
#[derive(Debug, Clone)]
pub struct VdsEntry {
    /// Source file path.  `"."` (or empty) means "this same file".
    pub source_file: String,
    /// Path of the source dataset within `source_file`.
    pub source_dataset: String,
    /// Region selected within the source dataset.
    pub source_selection: VdsSelection,
    /// Region of the virtual dataset that the source region maps onto.
    pub virtual_selection: VdsSelection,
}

/// The complete set of VDS mapping entries decoded from a global-heap block.
#[derive(Debug, Clone)]
pub struct VdsMapping {
    /// Mapping entries, in file order.
    pub entries: Vec<VdsEntry>,
}

/// Parse the VDS mapping block stored as global-heap object `heap_index` inside
/// the collection at `heap_address`.
///
/// `size_of_lengths` is the superblock's "Size of Lengths" field (typically 8);
/// it controls the width of the "Number of Entries" field.
pub fn parse_vds_mapping(
    file_data: &[u8],
    heap_address: u64,
    heap_index: u32,
    size_of_lengths: usize,
) -> Result<VdsMapping, OxiH5Error> {
    let heap = crate::global_heap::GlobalHeap::parse(file_data, heap_address)?;
    let index = u16::try_from(heap_index).map_err(|_| {
        OxiH5Error::Format(format!("VDS: heap object index {heap_index} out of range"))
    })?;
    let block = heap.object(index)?;
    parse_vds_block(block, size_of_lengths)
}

/// Parse a raw VDS mapping block (the contents of the global-heap object).
pub fn parse_vds_block(block: &[u8], size_of_lengths: usize) -> Result<VdsMapping, OxiH5Error> {
    let mut cur = Reader::new(block);
    let version = cur.u8()?;
    if version > 1 {
        return Err(OxiH5Error::Format(format!(
            "VDS block: unsupported version {version}"
        )));
    }
    let num_entries = cur.uint(size_of_lengths)?;
    let num_entries = usize::try_from(num_entries)
        .map_err(|_| OxiH5Error::Format("VDS block: entry count out of range".into()))?;
    // Guard against absurd counts that would otherwise pre-allocate huge vectors.
    if num_entries > block.len() {
        return Err(OxiH5Error::Format(format!(
            "VDS block: entry count {num_entries} exceeds block size {}",
            block.len()
        )));
    }

    // Version 1 begins each entry with flags that say where the name of the
    // source file is: in place, as a string (no flag); in an earlier entry,
    // whose number follows (1); or nowhere, because it is this file (4).
    let mut entries = Vec::with_capacity(num_entries);
    let mut file_names: Vec<String> = Vec::with_capacity(num_entries);
    for _ in 0..num_entries {
        let source_file = if version >= 1 {
            let flag = cur.u8()?;
            match flag {
                0 => cur.cstr()?,
                1 => {
                    let idx = usize::try_from(cur.uint(size_of_lengths)?).map_err(|_| {
                        OxiH5Error::Format("VDS block: filename reference out of range".into())
                    })?;
                    file_names.get(idx).cloned().ok_or_else(|| {
                        OxiH5Error::Format(format!(
                            "VDS block: filename reference {idx} has no prior entry"
                        ))
                    })?
                }
                4 => ".".to_string(),
                other => {
                    return Err(OxiH5Error::Format(format!(
                        "VDS block: unknown source-file flags {other}"
                    )))
                }
            }
        } else {
            cur.cstr()?
        };
        file_names.push(source_file.clone());
        let source_dataset = cur.cstr()?;
        let source_selection = parse_selection(&mut cur)?;
        let virtual_selection = parse_selection(&mut cur)?;
        entries.push(VdsEntry {
            source_file,
            source_dataset,
            source_selection,
            virtual_selection,
        });
    }
    // A trailing 4-byte checksum follows; it is not verified here.
    Ok(VdsMapping { entries })
}

/// The elements that `sel` selects in a dataspace of the given `shape`, as runs
/// `(first element, number of elements)`.
///
/// Elements are numbered in row-major order. The runs come in the order in which
/// HDF5 pairs a source selection with a virtual one: row-major, except that
/// points keep the order in which they were selected.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the selection does not fit into the shape.
pub fn selection_runs(
    sel: &VdsSelection,
    shape: &[u64],
) -> Result<Vec<(usize, usize)>, OxiH5Error> {
    let total = crate::limits::byte_len(shape, 1)?;
    let rank = shape.len();
    let mut strides = vec![1u64; rank];
    for d in (1..rank).rev() {
        strides[d - 1] = strides[d].saturating_mul(shape[d]);
    }
    if !matches!(sel, VdsSelection::None | VdsSelection::All) {
        // Checked before anything is enumerated, so that no more is enumerated
        // than the dataspace has.
        let fits = match sel.bounds() {
            Some(end) => end.len() == rank && end.iter().zip(shape).all(|(e, s)| e <= s),
            None => matches!(sel, VdsSelection::Points(p) if p.is_empty()),
        };
        if !fits {
            return Err(OxiH5Error::Format(format!(
                "VDS: a selection does not fit into the extent {shape:?}"
            )));
        }
    }
    let at = |coords: &[u64]| -> u64 { coords.iter().zip(&strides).map(|(c, s)| c * s).sum() };

    let mut runs: Vec<(u64, u64)> = Vec::new();
    match sel {
        VdsSelection::None => {}
        VdsSelection::All => runs.push((0, total as u64)),
        VdsSelection::Points(points) => runs.extend(points.iter().map(|p| (at(p), 1))),
        VdsSelection::Hyperslab(h) => {
            // Positions in one dimension times runs of the dimensions after it.
            runs.push((0, 1));
            for (d, stride) in h.dims.iter().zip(&strides).rev() {
                let inner = std::mem::take(&mut runs);
                let whole = inner.as_slice() == [(0, *stride)];
                for k in 0..d.count {
                    let start = d.start + k * d.stride;
                    if whole {
                        runs.push((start * stride, d.block * stride));
                        continue;
                    }
                    for position in start..start + d.block {
                        runs.extend(inner.iter().map(|(s, n)| (position * stride + s, *n)));
                    }
                }
                join_runs(&mut runs);
            }
        }
        VdsSelection::Blocks(blocks) => {
            for (first, last) in blocks {
                let dims: Vec<DimSelection> = first
                    .iter()
                    .zip(last)
                    .map(|(&start, &last)| DimSelection {
                        start,
                        stride: 1,
                        count: 1,
                        block: (last + 1).saturating_sub(start),
                    })
                    .collect();
                let block = VdsSelection::Hyperslab(Hyperslab { dims });
                let part = selection_runs(&block, shape)?;
                runs.extend(part.into_iter().map(|(s, n)| (s as u64, n as u64)));
            }
            runs.sort_unstable();
        }
    }
    join_runs(&mut runs);
    // The bounds were checked, so every number is below `total`.
    Ok(runs
        .into_iter()
        .filter(|&(_, n)| n > 0)
        .map(|(s, n)| (s as usize, n as usize))
        .collect())
}

/// Make one run of runs that follow one another without a gap.
fn join_runs(runs: &mut Vec<(u64, u64)>) {
    runs.dedup_by(|next, run| {
        let joined = run.0 + run.1 == next.0;
        if joined {
            run.1 += next.1;
        }
        joined
    });
}

/// Parse one serialized dataspace selection starting at the reader's cursor.
///
/// Every selection begins with `type: u32` then `version: u32` (HDF5's
/// `UINT32ENCODE(type); UINT32ENCODE(version)` preamble).
pub(crate) fn parse_selection(cur: &mut Reader<'_>) -> Result<VdsSelection, OxiH5Error> {
    let sel_type = cur.u32()?;
    let version = cur.u32()?;
    match sel_type {
        0 => {
            // None: reserved(4) + length(4, == 0).
            let _reserved = cur.u32()?;
            let _length = cur.u32()?;
            Ok(VdsSelection::None)
        }
        3 => {
            // All: reserved(4) + length(4, == 0).
            let _reserved = cur.u32()?;
            let _length = cur.u32()?;
            Ok(VdsSelection::All)
        }
        2 => parse_hyperslab_selection(cur, version),
        1 => parse_points(cur, version),
        other => Err(OxiH5Error::Format(format!(
            "VDS: unknown selection type {other}"
        ))),
    }
}

/// The number of dimensions of a selection.
fn parse_rank(cur: &mut Reader<'_>) -> Result<usize, OxiH5Error> {
    match cur.u32()? {
        rank @ 1..=32 => Ok(rank as usize),
        rank => Err(OxiH5Error::Format(format!(
            "VDS: a selection of rank {rank}"
        ))),
    }
}

/// The width in bytes of a selection's numbers.
fn parse_width(cur: &mut Reader<'_>) -> Result<usize, OxiH5Error> {
    match cur.u8()? {
        width @ (2 | 4 | 8) => Ok(width.into()),
        width => Err(OxiH5Error::Format(format!(
            "VDS: a selection with numbers of {width} bytes"
        ))),
    }
}

/// `count` lists of `rank` coordinates, if the block can hold so many.
fn parse_coordinates(
    cur: &mut Reader<'_>,
    count: u64,
    rank: usize,
    width: usize,
) -> Result<Vec<Vec<u64>>, OxiH5Error> {
    let count = usize::try_from(count)
        .ok()
        .filter(|&n| n <= cur.remaining() / (rank * width))
        .ok_or_else(|| {
            OxiH5Error::Format(format!(
                "VDS: {count} coordinates in the {} bytes left",
                cur.remaining()
            ))
        })?;
    (0..count)
        .map(|_| (0..rank).map(|_| cur.uint(width)).collect())
        .collect()
}

/// Parse a point selection whose `type` and `version` have been consumed.
///
/// * Version 1: `reserved(4), length(4), rank(4), count(4)`, then the
///   coordinates of 4 bytes each.
/// * Version 2: `width(1), rank(4), count(width)`, then the coordinates of
///   `width` bytes each.
fn parse_points(cur: &mut Reader<'_>, version: u32) -> Result<VdsSelection, OxiH5Error> {
    let (width, rank) = match version {
        1 => {
            cur.take(8)?;
            (4, parse_rank(cur)?)
        }
        2 => (parse_width(cur)?, parse_rank(cur)?),
        other => {
            return Err(OxiH5Error::NotImplemented(format!(
                "VDS: point selection of version {other}"
            )))
        }
    };
    let count = cur.uint(width)?;
    parse_coordinates(cur, count, rank, width).map(VdsSelection::Points)
}

/// Parse a hyperslab selection whose `type` and `version` have been consumed.
///
/// * Version 1: `reserved(4), length(4), rank(4), blocks(4)`, then the first
///   and last coordinates of each block, 4 bytes each.
/// * Version 2: `flags(1), length(4), rank(4)`, then `start, stride, count,
///   block` of each dimension, 8 bytes each.
/// * Version 3: `flags(1), width(1), rank(4)`, then with bit 0 of the flags the
///   same as version 2, and without it a count of blocks and the blocks as in
///   version 1, all numbers `width` bytes wide.
fn parse_hyperslab_selection(
    cur: &mut Reader<'_>,
    version: u32,
) -> Result<VdsSelection, OxiH5Error> {
    let (regular, width, rank) = match version {
        1 => {
            cur.take(8)?;
            (false, 4, parse_rank(cur)?)
        }
        2 => {
            let flags = cur.u8()?;
            cur.take(4)?;
            (flags & 1 != 0, 8, parse_rank(cur)?)
        }
        3 => {
            let flags = cur.u8()?;
            let width = parse_width(cur)?;
            (flags & 1 != 0, width, parse_rank(cur)?)
        }
        other => {
            return Err(OxiH5Error::NotImplemented(format!(
                "VDS: hyperslab selection of version {other}"
            )))
        }
    };
    if !regular {
        let count = cur.uint(width)?;
        return parse_blocks(cur, rank, count, width);
    }
    // All bits set stand for "unlimited", whatever the width.
    let unlimited = u64::MAX >> (64 - 8 * width);
    let widen = |n: u64| if n == unlimited { UNLIMITED } else { n };
    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        dims.push(DimSelection {
            start: cur.uint(width)?,
            stride: cur.uint(width)?.max(1),
            count: widen(cur.uint(width)?),
            block: widen(cur.uint(width)?),
        });
    }
    Ok(VdsSelection::Hyperslab(Hyperslab { dims }))
}

/// Parse a list of blocks, first and last coordinates of each. Blocks that form
/// a regular pattern become a regular hyperslab.
fn parse_blocks(
    cur: &mut Reader<'_>,
    rank: usize,
    count: u64,
    width: usize,
) -> Result<VdsSelection, OxiH5Error> {
    if count == 0 {
        return Ok(VdsSelection::None);
    }
    let corners = parse_coordinates(cur, count.saturating_mul(2), rank, width)?;
    let blocks: Vec<(Vec<u64>, Vec<u64>)> = corners
        .chunks_exact(2)
        .map(|c| (c[0].clone(), c[1].clone()))
        .collect();
    if let Some((first, last)) = blocks.iter().find(|(first, last)| {
        first
            .iter()
            .zip(last)
            .any(|(f, l)| f > l || *l == UNLIMITED)
    }) {
        return Err(OxiH5Error::Format(format!(
            "VDS: a block from {first:?} to {last:?}"
        )));
    }
    if let [(first, last)] = blocks.as_slice() {
        let dims = first
            .iter()
            .zip(last)
            .map(|(&start, &last)| DimSelection {
                start,
                stride: 1,
                count: 1,
                block: last - start + 1,
            })
            .collect();
        return Ok(VdsSelection::Hyperslab(Hyperslab { dims }));
    }
    Ok(match fold_regular_blocks(&blocks, rank) {
        Some(h) => VdsSelection::Hyperslab(h),
        None => VdsSelection::Blocks(blocks),
    })
}

/// Attempt to fold an explicit block list into a single regular hyperslab.
/// Returns `None` when the blocks do not form a regular grid varying along a
/// single dimension.
fn fold_regular_blocks(blocks: &[(Vec<u64>, Vec<u64>)], rank: usize) -> Option<Hyperslab> {
    let (first_start, first_end) = &blocks[0];
    let block_size: Vec<u64> = first_start
        .iter()
        .zip(first_end.iter())
        .map(|(&s, &e)| e.saturating_sub(s) + 1)
        .collect();

    // Identify the single dimension along which the start offset varies.
    let mut varying_dim = None;
    for (b_start, b_end) in &blocks[1..] {
        for d in 0..rank {
            let bsz = b_end[d].saturating_sub(b_start[d]) + 1;
            if bsz != block_size[d] {
                return None; // block size must be constant across blocks
            }
            if b_start[d] != first_start[d] {
                match varying_dim {
                    None => varying_dim = Some(d),
                    Some(vd) if vd == d => {}
                    Some(_) => return None, // varies along more than one dim
                }
            }
        }
    }
    let vd = varying_dim?;

    // Collect the sorted, unique start offsets along the varying dimension and
    // check they are equally spaced.
    let mut starts: Vec<u64> = blocks.iter().map(|(s, _)| s[vd]).collect();
    starts.sort_unstable();
    starts.dedup();
    if starts.len() != blocks.len() {
        return None; // duplicate / overlapping blocks
    }
    let stride = starts[1] - starts[0];
    if stride == 0 {
        return None;
    }
    for w in starts.windows(2) {
        if w[1] - w[0] != stride {
            return None;
        }
    }

    let mut dims = Vec::with_capacity(rank);
    for d in 0..rank {
        if d == vd {
            dims.push(DimSelection {
                start: starts[0],
                stride,
                count: starts.len() as u64,
                block: block_size[d],
            });
        } else {
            dims.push(DimSelection {
                start: first_start[d],
                stride: 1,
                count: 1,
                block: block_size[d],
            });
        }
    }
    Some(Hyperslab { dims })
}

/// A tiny bounds-checked little-endian cursor over the mapping block bytes.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Number of bytes not yet consumed.
    ///
    /// `pos` never exceeds `data.len()` (every advance goes through
    /// [`Reader::take`], which bounds-checks before updating `pos`), so this
    /// subtraction cannot underflow.
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], OxiH5Error> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| OxiH5Error::Format("VDS block: length overflow".into()))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| OxiH5Error::Format("VDS block: unexpected end of data".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, OxiH5Error> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, OxiH5Error> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Read an unsigned integer of `width` bytes (little-endian).
    pub(crate) fn uint(&mut self, width: usize) -> Result<u64, OxiH5Error> {
        if width == 0 || width > 8 {
            return Err(OxiH5Error::Format(format!(
                "VDS block: unsupported integer width {width}"
            )));
        }
        let b = self.take(width)?;
        let mut buf = [0u8; 8];
        buf[..width].copy_from_slice(b);
        Ok(u64::from_le_bytes(buf))
    }

    /// Read a NUL-terminated UTF-8 string, consuming the terminator.
    fn cstr(&mut self) -> Result<String, OxiH5Error> {
        let start = self.pos;
        let nul = self.data[start..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| OxiH5Error::Format("VDS block: unterminated string".into()))?;
        let bytes = &self.data[start..start + nul];
        let s = std::str::from_utf8(bytes)
            .map_err(|_| OxiH5Error::Format("VDS block: non-UTF-8 string".into()))?
            .to_string();
        self.pos = start + nul + 1; // skip the NUL
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode an "all" selection: type(4)=3, version(4)=1, reserved(4), length(4).
    fn enc_all() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&1u32.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v
    }

    /// Encode a version-3 regular hyperslab selection with 2-byte value encoding,
    /// matching what HDF5 writes for VDS mappings.
    fn enc_hyper_v3(dims: &[(u16, u16, u16, u16)]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&2u32.to_le_bytes()); // type = hyperslab
        v.extend_from_slice(&3u32.to_le_bytes()); // version 3
        v.push(0x01); // flags: regular
        v.push(2); // enc_size = 2 bytes per value
        v.extend_from_slice(&(dims.len() as u32).to_le_bytes()); // rank
        for &(s, st, c, b) in dims {
            v.extend_from_slice(&s.to_le_bytes());
            v.extend_from_slice(&st.to_le_bytes());
            v.extend_from_slice(&c.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
        }
        v
    }

    fn build_block(entries: &[(&str, &str, Vec<u8>, Vec<u8>)]) -> Vec<u8> {
        let mut v = Vec::new();
        v.push(0); // version
        v.extend_from_slice(&(entries.len() as u64).to_le_bytes()); // num entries (8 bytes)
        for (file, dset, src_sel, virt_sel) in entries {
            v.extend_from_slice(file.as_bytes());
            v.push(0);
            v.extend_from_slice(dset.as_bytes());
            v.push(0);
            v.extend_from_slice(src_sel);
            v.extend_from_slice(virt_sel);
        }
        v.extend_from_slice(&0u32.to_le_bytes()); // checksum placeholder
        v
    }

    #[test]
    fn parse_all_to_all_entry() {
        let block = build_block(&[(".", "src", enc_all(), enc_all())]);
        let mapping = parse_vds_block(&block, 8).unwrap();
        assert_eq!(mapping.entries.len(), 1);
        let e = &mapping.entries[0];
        assert_eq!(e.source_file, ".");
        assert_eq!(e.source_dataset, "src");
        assert_eq!(e.source_selection, VdsSelection::All);
        assert_eq!(e.virtual_selection, VdsSelection::All);
    }

    #[test]
    fn parse_hyperslab_v2_entry() {
        let src = enc_hyper_v3(&[(0, 1, 4, 1)]);
        let virt = enc_hyper_v3(&[(2, 1, 4, 1)]);
        let block = build_block(&[("ext.h5", "data", src, virt)]);
        let mapping = parse_vds_block(&block, 8).unwrap();
        let e = &mapping.entries[0];
        assert_eq!(e.source_file, "ext.h5");
        match &e.virtual_selection {
            VdsSelection::Hyperslab(hs) => {
                assert_eq!(hs.dims.len(), 1);
                assert_eq!(hs.dims[0].start, 2);
                assert_eq!(hs.dims[0].count, 4);
            }
            other => panic!("expected hyperslab, got {other:?}"),
        }
    }

    #[test]
    fn parse_via_global_heap() {
        let block = build_block(&[(".", "s", enc_all(), enc_all())]);
        let gcol = crate::global_heap::build_gcol_for_test(&[(1, &block)]);
        let mapping = parse_vds_mapping(&gcol, 0, 1, 8).unwrap();
        assert_eq!(mapping.entries.len(), 1);
    }

    #[test]
    fn reject_bad_version() {
        let mut block = build_block(&[(".", "s", enc_all(), enc_all())]);
        block[0] = 9; // bad version
        assert!(parse_vds_block(&block, 8).is_err());
    }

    #[test]
    fn truncated_block_errors() {
        let block = build_block(&[(".", "s", enc_all(), enc_all())]);
        let truncated = &block[..block.len() - 12];
        assert!(parse_vds_block(truncated, 8).is_err());
    }

    /// Build a version-1 block (filename deduplication): entry 0 stores the
    /// filename inline, entry 1 back-references it.
    fn build_block_v1(file: &str, entries: &[(&str, Vec<u8>, Vec<u8>)]) -> Vec<u8> {
        let mut v = Vec::new();
        v.push(1); // version 1
        v.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (i, (dset, src_sel, virt_sel)) in entries.iter().enumerate() {
            if i == 0 {
                v.push(0); // flag: inline
                v.extend_from_slice(file.as_bytes());
                v.push(0);
            } else {
                v.push(1); // flag: reference
                v.extend_from_slice(&0u64.to_le_bytes()); // ref entry 0
            }
            v.extend_from_slice(dset.as_bytes());
            v.push(0);
            v.extend_from_slice(src_sel);
            v.extend_from_slice(virt_sel);
        }
        v.extend_from_slice(&0u32.to_le_bytes()); // checksum
        v
    }

    #[test]
    fn parse_v1_dedup_filenames() {
        let block = build_block_v1(
            "shared.h5",
            &[
                ("a", enc_all(), enc_hyper_v3(&[(0, 1, 4, 1)])),
                ("b", enc_all(), enc_hyper_v3(&[(4, 1, 4, 1)])),
            ],
        );
        let mapping = parse_vds_block(&block, 8).unwrap();
        assert_eq!(mapping.entries.len(), 2);
        assert_eq!(mapping.entries[0].source_file, "shared.h5");
        assert_eq!(mapping.entries[1].source_file, "shared.h5"); // resolved via reference
        assert_eq!(mapping.entries[0].source_dataset, "a");
        assert_eq!(mapping.entries[1].source_dataset, "b");
    }

    // -----------------------------------------------------------------------
    // Regression: an implausible version-1 hyperslab block count must error,
    // not attempt a huge up-front allocation.
    //
    // `num_blocks` is a raw `u32` read straight off disk with no upstream
    // bound; before the fix, `Vec::with_capacity(num_blocks)` in
    // `parse_blocks` would try to reserve capacity for up to
    // `u32::MAX` `(Vec<u64>, Vec<u64>)` tuples, aborting the process with an
    // OOM well before any of those blocks were actually read from the
    // (tiny) input buffer. Found by fuzzing
    // (`fuzz/fuzz_targets/fuzz_vds.rs`, OOM on a 39-byte input).
    // -----------------------------------------------------------------------

    #[test]
    fn test_hyperslab_v1_num_blocks_implausible_rejected_not_oom() {
        let data: &[u8] = &[0u8; 8]; // far too small to hold even one block
        let mut cur = Reader::new(data);
        let result = parse_blocks(&mut cur, 2, u32::MAX.into(), 4);
        assert!(
            result.is_err(),
            "an implausible block count must return an error, not attempt a huge allocation"
        );
    }

    /// Same hazard, exercised through the public parsing entry point
    /// (`parse_selection`, as reached from `parse_vds_block`) rather than
    /// calling the private helper directly.
    #[test]
    fn test_parse_selection_hyperslab_v1_huge_num_blocks_rejected_not_oom() {
        let mut v = Vec::new();
        v.extend_from_slice(&2u32.to_le_bytes()); // selection type = hyperslab
        v.extend_from_slice(&1u32.to_le_bytes()); // version 1
        v.extend_from_slice(&0u32.to_le_bytes()); // reserved
        v.extend_from_slice(&0u32.to_le_bytes()); // length
        v.extend_from_slice(&2u32.to_le_bytes()); // rank = 2
        v.extend_from_slice(&u32::MAX.to_le_bytes()); // num_blocks = implausible
        let mut cur = Reader::new(&v);
        let result = parse_selection(&mut cur);
        assert!(
            result.is_err(),
            "an implausible v1 block count must return an error, not attempt a huge allocation"
        );
    }

    fn slab(dims: &[(u64, u64, u64, u64)]) -> VdsSelection {
        let dims = dims
            .iter()
            .map(|&(start, stride, count, block)| DimSelection {
                start,
                stride,
                count,
                block,
            })
            .collect();
        VdsSelection::Hyperslab(Hyperslab { dims })
    }

    #[test]
    fn runs_are_row_major_and_as_long_as_possible() {
        let runs = |sel: &VdsSelection, shape: &[u64]| selection_runs(sel, shape).expect("fits");
        assert_eq!(runs(&VdsSelection::All, &[2, 3]), [(0, 6)]);
        assert_eq!(runs(&VdsSelection::All, &[]), [(0, 1)]);
        assert_eq!(runs(&VdsSelection::None, &[2, 3]), []);
        assert_eq!(runs(&slab(&[(1, 1, 2, 1)]), &[6]), [(1, 2)]);
        // Whole rows are one run, columns are one run per row.
        assert_eq!(
            runs(&slab(&[(1, 1, 2, 1), (0, 1, 3, 1)]), &[4, 3]),
            [(3, 6)]
        );
        let columns = slab(&[(0, 1, 2, 1), (0, 3, 2, 2)]);
        assert_eq!(runs(&columns, &[2, 5]), [(0, 2), (3, 4), (8, 2)]);
        // Blocks beside one another take turns, row by row.
        let blocks = VdsSelection::Blocks(vec![(vec![0, 0], vec![1, 0]), (vec![0, 2], vec![0, 3])]);
        assert_eq!(runs(&blocks, &[2, 4]), [(0, 1), (2, 3)]);
        let points = VdsSelection::Points(vec![vec![1, 1], vec![0, 0], vec![0, 1]]);
        assert_eq!(runs(&points, &[2, 4]), [(5, 1), (0, 2)]);
    }

    #[test]
    fn a_selection_outside_the_extent_is_an_error() {
        for sel in [
            slab(&[(5, 1, 2, 1)]),
            slab(&[(0, u64::MAX, 3, 1)]),
            slab(&[(0, 1, UNLIMITED, 1)]),
            slab(&[(0, 1, 1, 1), (0, 1, 1, 1)]),
            VdsSelection::Points(vec![vec![6]]),
            VdsSelection::Blocks(vec![(vec![0], vec![u64::MAX])]),
        ] {
            assert!(selection_runs(&sel, &[6]).is_err(), "{sel:?}");
        }
    }

    #[test]
    fn an_unlimited_selection_ends_where_the_data_does() {
        // Two of every five from 1 on.
        let sel = slab(&[(1, 5, UNLIMITED, 2)]);
        let (_, d) = sel.unlimited().expect("unlimited");
        for size in 0..30 {
            let len = unlimited_len(d, size);
            let runs = selection_runs(&sel.clipped(size), &[size]).expect("fits");
            let selected: usize = runs.iter().map(|r| r.1).sum();
            assert_eq!(selected as u64, len, "size {size}");
            let extent = unlimited_extent(d, len);
            assert!(extent <= size, "size {size}");
            assert_eq!(unlimited_len(d, extent), len, "size {size}");
        }
        let all = slab(&[(3, 1, 1, UNLIMITED)]);
        assert_eq!(
            selection_runs(&all.clipped(9), &[9]).expect("fits"),
            [(3, 6)]
        );
    }

    #[test]
    fn numbers_of_any_width_and_irregular_blocks_are_read() {
        let mut v = [2u32, 3].map(u32::to_le_bytes).concat();
        v.extend([0, 2]); // not regular, two bytes
        v.extend(2u32.to_le_bytes());
        for n in [2u16, 0, 0, 1, 2, 5, 7, 7, 9] {
            v.extend(n.to_le_bytes());
        }
        let sel = parse_selection(&mut Reader::new(&v)).expect("blocks");
        let blocks = vec![(vec![0, 0], vec![1, 2]), (vec![5, 7], vec![7, 9])];
        assert_eq!(sel, VdsSelection::Blocks(blocks));

        let mut v = [2u32, 2].map(u32::to_le_bytes).concat();
        v.push(1);
        v.extend([32u32, 1].map(u32::to_le_bytes).concat());
        for n in [4, 1, u64::MAX, 1] {
            v.extend(n.to_le_bytes());
        }
        let sel = parse_selection(&mut Reader::new(&v)).expect("version 2");
        assert_eq!(sel, slab(&[(4, 1, UNLIMITED, 1)]));

        let mut v = [1u32, 1, 0, 24, 2, 2].map(u32::to_le_bytes).concat();
        v.extend([3u32, 4, 0, 1].map(u32::to_le_bytes).concat());
        let sel = parse_selection(&mut Reader::new(&v)).expect("points");
        assert_eq!(sel, VdsSelection::Points(vec![vec![3, 4], vec![0, 1]]));
    }
}
