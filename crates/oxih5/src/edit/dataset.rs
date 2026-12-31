//! Growing datasets and writing parts of them.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;

use oxih5_core::OxiH5Error;
use oxih5_format::btree_v2::ChunkRecord;
use oxih5_format::chunked::{stored_chunks, DatasetShape};
use oxih5_format::edit::{Changes, ChunkIndexSite, ObjectHeader};
use oxih5_format::filter_encode::encode_chunk;
use oxih5_format::filters::apply_pipeline_sized;
use oxih5_format::message::LayoutInfo;
use oxih5_format::{limits, Hyperslab};

use super::{FileEditor, TreeK};
use crate::dataset_info::DatasetInfo;
use crate::File;

const DATASPACE: u16 = 0x0001;
const LAYOUT: u16 = 0x0008;
/// The stored chunks of a dataset by position, kept between calls so that
/// appending again and again does not read the whole index every time.
pub(super) type KnownChunks = HashMap<Vec<u64>, ChunkRecord>;

/// A selected coordinate: its rank among the selected ones, and itself.
type Selected = (u64, u64);

impl FileEditor {
    /// Enlarge a chunked dataset within its maximum dimensions.
    ///
    /// The new elements read as the fill value until they are written.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotFound`] without a dataset at `path`;
    /// [`OxiH5Error::Format`] when `shape` has another rank, is smaller in any
    /// dimension, or exceeds the maximum; [`OxiH5Error::NotImplemented`] for a
    /// filter that this library cannot apply, if a chunk has to be filtered
    /// anew.
    pub fn extend_dataset(&mut self, path: &str, shape: &[usize]) -> Result<(), OxiH5Error> {
        self.change_dataset(path, |site, changes| site.extend(changes, &wide(shape)))
    }

    /// Enlarge a dataset along its first dimension by the rows in `data`, and
    /// write them there.
    ///
    /// `data` holds whole rows, in the dataset's own datatype and byte order.
    ///
    /// # Errors
    ///
    /// Those of [`FileEditor::extend_dataset`] and
    /// [`FileEditor::write_dataset_slice`].
    pub fn append(&mut self, path: &str, data: &[u8]) -> Result<(), OxiH5Error> {
        self.change_dataset(path, |site, changes| {
            let mut dims = site.info.dims.clone();
            let Some((first, rest)) = dims.split_first_mut() else {
                return Err(OxiH5Error::Format(
                    "a scalar dataset has no rows to append to".into(),
                ));
            };
            let row = limits::byte_len(rest, site.elem_size)?;
            if row == 0 || data.len() % row != 0 {
                return Err(OxiH5Error::Format(format!(
                    "{} bytes are not a whole number of rows of {row} bytes",
                    data.len()
                )));
            }
            let start = *first;
            *first = start
                .checked_add((data.len() / row) as u64)
                .ok_or(OxiH5Error::DataTruncated)?;
            let mut ranges: Vec<Range<u64>> = dims.iter().map(|&n| 0..n).collect();
            ranges[0].start = start;
            site.extend(changes, &dims)?;
            site.write(changes, &Hyperslab::contiguous(&ranges), data)
        })
    }

    /// Overwrite a range of each dimension of a dataset, the counterpart of
    /// [`File::dataset_slice`].
    ///
    /// `data` is in row-major order, in the dataset's own datatype and byte
    /// order; integers that use only some of their bits are given as ordinary
    /// ones, as they are read. A filtered chunk is written to a new place, others are overwritten
    /// where they are.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotFound`] without a dataset at `path`;
    /// [`OxiH5Error::Format`] when the ranges are outside the dataset or `data`
    /// has another length; [`OxiH5Error::NotImplemented`] for a filter that
    /// this library cannot apply, for values that are kept elsewhere (external
    /// files, virtual datasets), and for elements of variable length and
    /// references, whose bytes are addresses in the file.
    pub fn write_dataset_slice(
        &mut self,
        path: &str,
        ranges: &[Range<usize>],
        data: &[u8],
    ) -> Result<(), OxiH5Error> {
        if ranges.iter().any(|r| r.end < r.start) {
            return Err(OxiH5Error::Format(format!("invalid ranges {ranges:?}")));
        }
        let ranges: Vec<Range<u64>> = ranges
            .iter()
            .map(|r| r.start as u64..r.end as u64)
            .collect();
        self.write_dataset_hyperslab(path, &Hyperslab::contiguous(&ranges), data)
    }

    /// Overwrite a strided selection of a dataset, the counterpart of
    /// [`File::dataset_hyperslab`]. See [`FileEditor::write_dataset_slice`].
    ///
    /// # Errors
    ///
    /// Those of [`FileEditor::write_dataset_slice`].
    pub fn write_dataset_hyperslab(
        &mut self,
        path: &str,
        selection: &Hyperslab,
        data: &[u8],
    ) -> Result<(), OxiH5Error> {
        self.change_dataset(path, |site, changes| site.write(changes, selection, data))
    }

    fn change_dataset(
        &mut self,
        path: &str,
        work: impl FnOnce(&mut Site<'_>, &mut Changes<'_>) -> Result<(), OxiH5Error>,
    ) -> Result<(), OxiH5Error> {
        let mut known = std::mem::take(&mut self.known);
        // On an error, what is known may be wrong, so it is dropped.
        self.known = self.change(|view, changes| {
            let address = view.resolve_dataset_header_addr(path)?;
            let mut site = Site::open(view, changes, address, path, known.remove(&address))?;
            work(&mut site, changes)?;
            let chunks = site.finish(changes)?;
            known.extend(chunks.map(|c| (address, c)));
            Ok(known)
        })?;
        Ok(())
    }
}

fn wide(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|&n| n as u64).collect()
}

/// A dataset that is being changed.
struct Site<'v> {
    view: &'v File,
    path: &'v str,
    header: ObjectHeader,
    info: DatasetInfo,
    elem_size: usize,
    chunk_k: u16,
    known: Option<KnownChunks>,
}

/// Chunks without an index are kept in a table here, and when a dataset grows
/// each new one is filled.
const MAX_IMPLICIT_CHUNKS: u64 = 1 << 24;

/// The shape of a dataset's chunks.
struct Chunks {
    dims: Vec<u64>,
    bytes: usize,
    /// Partial chunks at the edge bypass the filters.
    partial_unfiltered: bool,
}

impl<'v> Site<'v> {
    fn open(
        view: &'v File,
        changes: &Changes<'_>,
        address: u64,
        path: &'v str,
        known: Option<KnownChunks>,
    ) -> Result<Self, OxiH5Error> {
        let info = DatasetInfo::read(view, address, path)?;
        let elem_size = info.elem_size()?;
        Ok(Self {
            view,
            path,
            header: ObjectHeader::read(changes, address)?,
            info,
            elem_size,
            chunk_k: TreeK::read(&view.data)?.chunk,
            known,
        })
    }

    fn finish(mut self, changes: &mut Changes<'_>) -> Result<Option<KnownChunks>, OxiH5Error> {
        self.header.write(changes)?;
        Ok(self.known)
    }

    fn unsupported(&self, what: &str) -> OxiH5Error {
        OxiH5Error::NotImplemented(format!("dataset '{}': {what}", self.path))
    }

    fn chunks(&self) -> Result<Chunks, OxiH5Error> {
        let LayoutInfo::Chunked {
            chunk_dims,
            partial_chunks_unfiltered,
            ..
        } = &self.info.layout
        else {
            return Err(OxiH5Error::Format(format!(
                "dataset '{}' is not chunked, so its size is fixed",
                self.path
            )));
        };
        let dims = chunk_dims
            .get(..self.info.dims.len())
            .ok_or_else(|| OxiH5Error::Format("chunks of a lower rank than the dataset".into()))?
            .to_vec();
        let bytes = limits::byte_len(&dims, self.elem_size)?;
        Ok(Chunks {
            dims,
            bytes,
            partial_unfiltered: *partial_chunks_unfiltered,
        })
    }

    fn layout_message(&self) -> Result<&[u8], OxiH5Error> {
        self.header
            .message(LAYOUT)
            .map(|m| m.data.as_slice())
            .ok_or_else(|| OxiH5Error::Format("no layout message".into()))
    }

    fn with_index<T>(
        &self,
        work: impl FnOnce(ChunkIndexSite<'_>) -> Result<T, OxiH5Error>,
    ) -> Result<T, OxiH5Error> {
        work(ChunkIndexSite {
            layout: self.layout_message()?,
            dims: &self.info.dims,
            max_dims: self.info.max_dims.as_deref(),
            filtered: !self.info.filters.filters.is_empty(),
            btree_k: self.chunk_k,
        })
    }

    /// Make sure that the stored chunks are known.
    fn know_chunks(&mut self) -> Result<(), OxiH5Error> {
        if self.known.is_some() {
            return Ok(());
        }
        let mut layout = self.info.layout.clone();
        if let LayoutInfo::Chunked {
            partial_chunks_unfiltered,
            ..
        } = &mut layout
        {
            // It would hide what the index says about the filters.
            *partial_chunks_unfiltered = false;
        }
        let shape = DatasetShape {
            dims: &self.info.dims,
            max_dims: self.info.max_dims.as_deref(),
        };
        let stored = stored_chunks(&self.view.data, &layout, shape, self.elem_size, None)?;
        let rank = self.info.dims.len();
        let by_position = |c: &ChunkRecord| {
            let mut c = c.clone();
            c.offsets.truncate(rank);
            (c.offsets.clone(), c)
        };
        self.known = Some(stored.iter().map(by_position).collect());
        Ok(())
    }

    fn extend(&mut self, changes: &mut Changes<'_>, dims: &[u64]) -> Result<(), OxiH5Error> {
        let old = self.info.dims.clone();
        let bad = |what: String| OxiH5Error::Format(format!("dataset '{}': {what}", self.path));
        if dims.len() != old.len() {
            return Err(bad(format!("shape {dims:?} for one of {old:?}")));
        }
        if dims == old {
            return Ok(());
        }
        if dims.iter().zip(&old).any(|(new, old)| new < old) {
            return Err(bad(format!("shape {dims:?} is smaller than {old:?}")));
        }
        let max = self.info.max_dims.as_ref().unwrap_or(&old);
        if dims.iter().zip(max).any(|(new, max)| new > max) {
            return Err(bad(format!("shape {dims:?} exceeds the maximum {max:?}")));
        }
        let chunks = self.chunks()?;
        self.know_chunks()?;

        let mut body = self.header.own_message(DATASPACE)?.to_vec();
        // The dimensions follow a header of eight bytes in version 1 and of four
        // in version 2.
        let at = if body.first() == Some(&1) { 8 } else { 4 };
        let new: Vec<u8> = dims.iter().flat_map(|n| n.to_le_bytes()).collect();
        body.get_mut(at..at + new.len())
            .ok_or(OxiH5Error::DataTruncated)?
            .copy_from_slice(&new);
        self.header.replace(DATASPACE, body)?;
        self.info.dims = dims.to_vec();

        self.reserve_implicit(changes, &chunks, &old)?;
        self.filter_completed(changes, &chunks, &old)
    }

    /// Without an index there is no telling that a chunk was never written, so
    /// the new ones are filled.
    fn reserve_implicit(
        &mut self,
        changes: &mut Changes<'_>,
        chunks: &Chunks,
        old: &[u64],
    ) -> Result<(), OxiH5Error> {
        let Some(bytes) = self.with_index(|i| i.implicit_bytes())? else {
            return Ok(());
        };
        let fill = limits::alloc_filled(chunks.bytes, self.info.stored_fill.as_deref(), None)?;
        let is_new = self.with_index(|i| i.implicit_address(&vec![0; old.len()]))?;
        if is_new.is_none() {
            let address = changes.allocate(bytes)?;
            let body = self.with_index(|i| i.with_address(address))?;
            self.header.replace(LAYOUT, body)?;
        }
        let count = self
            .info
            .dims
            .iter()
            .zip(&chunks.dims)
            .try_fold(1u64, |all, (n, c)| all.checked_mul(n.div_ceil(*c)))
            .filter(|&count| count <= MAX_IMPLICIT_CHUNKS);
        if count.is_none() {
            return Err(self.unsupported("more than 2^24 chunks without an index"));
        }
        // New blocks are zero already.
        let write_fill = is_new.is_some() || fill.iter().any(|&b| b != 0);
        let mut grid = Vec::new();
        for (n, c) in self.info.dims.iter().zip(&chunks.dims) {
            grid.push((0..n.div_ceil(*c)).map(|i| i * c).collect::<Vec<_>>());
        }
        for offsets in product(&grid) {
            let existed = is_new.is_some() && offsets.iter().zip(old).all(|(o, n)| o < n);
            if existed {
                continue;
            }
            let Some(address) = self.with_index(|i| i.implicit_address(&offsets))? else {
                continue;
            };
            if write_fill {
                changes.write(address, &fill)?;
            }
            let record = ChunkRecord {
                address,
                size: chunk_size(chunks.bytes)?,
                filter_mask: 0,
                offsets: offsets.clone(),
            };
            self.known
                .get_or_insert_with(HashMap::new)
                .insert(offsets, record);
        }
        Ok(())
    }

    /// Chunks that were partial and are no longer have to be filtered now.
    fn filter_completed(
        &mut self,
        changes: &mut Changes<'_>,
        chunks: &Chunks,
        old: &[u64],
    ) -> Result<(), OxiH5Error> {
        if !chunks.partial_unfiltered || self.info.filters.filters.is_empty() {
            return Ok(());
        }
        let mut records = Vec::new();
        for record in self.known.iter().flat_map(HashMap::values) {
            if is_partial(&record.offsets, &chunks.dims, old)
                && !is_partial(&record.offsets, &chunks.dims, &self.info.dims)
            {
                let data = changes.read(record.address, record.size as usize)?;
                let (encoded, filter_mask) = encode_chunk(&data, &self.info.filters)?;
                records.push(ChunkRecord {
                    address: changes.append(&encoded)?,
                    size: chunk_size(encoded.len())?,
                    filter_mask,
                    offsets: record.offsets.clone(),
                });
            }
        }
        self.store(changes, records)
    }

    /// Enter chunks into the index.
    fn store(
        &mut self,
        changes: &mut Changes<'_>,
        mut records: Vec<ChunkRecord>,
    ) -> Result<(), OxiH5Error> {
        if records.is_empty() {
            return Ok(());
        }
        records.sort_by(|a, b| a.offsets.cmp(&b.offsets));
        let body = self.with_index(|i| i.store(changes, &records))?;
        if body != self.layout_message()? {
            self.header.replace(LAYOUT, body)?;
        }
        let known = self.known.get_or_insert_with(HashMap::new);
        known.extend(records.into_iter().map(|r| (r.offsets.clone(), r)));
        Ok(())
    }

    fn write(
        &mut self,
        changes: &mut Changes<'_>,
        selection: &Hyperslab,
        data: &[u8],
    ) -> Result<(), OxiH5Error> {
        let bad = |what: String| OxiH5Error::Format(format!("dataset '{}': {what}", self.path));
        selection.validate()?;
        let dims = &self.info.dims;
        let inside = selection.dims.len() == dims.len()
            && selection
                .bounding_ranges()
                .iter()
                .zip(dims)
                .all(|(r, &n)| r.end <= n);
        if !inside {
            return Err(bad(format!("the selection is outside the shape {dims:?}")));
        }
        let counts = selection.output_shape();
        let expected = limits::byte_len(&counts, self.elem_size)?;
        if data.len() != expected {
            return Err(bad(format!(
                "{} bytes for a selection of {expected}",
                data.len()
            )));
        }
        if self.info.dtype.contains_addresses() {
            return Err(self.unsupported(
                "elements of variable length and references are addresses in the file",
            ));
        }
        if data.is_empty() {
            return Ok(());
        }
        // Values come as they are read: with ordinary numbers for those that are
        // stored in another form.
        let mut stored = Cow::Borrowed(data);
        if let Some(reduced) = &self.info.reduced {
            reduced.narrow(stored.to_mut())?;
        }
        let data = &*stored;
        let selected: Vec<Vec<Selected>> = selection
            .dims
            .iter()
            .map(|d| {
                let blocks = (0..d.count).map(|k| d.start + k * d.stride);
                let coordinates = blocks.flat_map(|b| b..b + d.block);
                (0u64..).zip(coordinates).collect()
            })
            .collect();
        match &self.info.layout {
            LayoutInfo::Chunked { .. } => self.write_chunks(changes, &selected, data),
            LayoutInfo::Contiguous { .. } if self.info.external.is_empty() => {
                self.write_contiguous(changes, &selected, data)
            }
            LayoutInfo::Compact { data: old } => {
                let mut values = old.clone();
                let parts: Vec<&[Selected]> = selected.iter().map(Vec::as_slice).collect();
                scatter(
                    data,
                    &counts,
                    &mut values,
                    &self.info.dims,
                    &parts,
                    self.elem_size,
                )?;
                // The values are the last part of the message but for padding.
                let mut body = self.layout_message()?.to_vec();
                let at = match body.first() {
                    Some(1 | 2) => 12 + usize::from(body[1]) * 4,
                    _ => 4,
                };
                body.get_mut(at..at + values.len())
                    .ok_or(OxiH5Error::DataTruncated)?
                    .copy_from_slice(&values);
                self.header.replace(LAYOUT, body)
            }
            LayoutInfo::Contiguous { .. } => {
                Err(self.unsupported("the values are in external files"))
            }
            LayoutInfo::VirtualDataset { .. } => {
                Err(self.unsupported("the values are in other datasets"))
            }
        }
    }

    fn write_contiguous(
        &mut self,
        changes: &mut Changes<'_>,
        selected: &[Vec<Selected>],
        data: &[u8],
    ) -> Result<(), OxiH5Error> {
        let LayoutInfo::Contiguous {
            mut data_address, ..
        } = self.info.layout
        else {
            return Err(OxiH5Error::TypeMismatch);
        };
        let len = limits::byte_len(&self.info.dims, self.elem_size)?;
        if data_address == u64::MAX {
            let values = limits::alloc_filled(len, self.info.stored_fill.as_deref(), None)?;
            data_address = changes.append(&values)?;
            let mut body = self.layout_message()?.to_vec();
            let old_version = matches!(body.first(), Some(1 | 2));
            let at = if old_version { 8 } else { 2 };
            body[at..at + 8].copy_from_slice(&data_address.to_le_bytes());
            if !old_version {
                body[10..18].copy_from_slice(&(len as u64).to_le_bytes());
            }
            self.header.replace(LAYOUT, body)?;
        }
        let counts: Vec<u64> = selected.iter().map(|s| s.len() as u64).collect();
        let parts: Vec<&[Selected]> = selected.iter().map(Vec::as_slice).collect();
        for_each_run(&counts, &self.info.dims, &parts, |from, to, n| {
            let size = self.elem_size;
            let piece = &data[from as usize * size..][..n as usize * size];
            changes.write(data_address + to * size as u64, piece)
        })
    }

    fn write_chunks(
        &mut self,
        changes: &mut Changes<'_>,
        selected: &[Vec<Selected>],
        data: &[u8],
    ) -> Result<(), OxiH5Error> {
        let chunks = self.chunks()?;
        self.know_chunks()?;
        let counts: Vec<u64> = selected.iter().map(|s| s.len() as u64).collect();
        let has_filters = !self.info.filters.filters.is_empty();

        // The selected coordinates of each dimension by chunk, relative to it.
        let grid: Vec<Vec<(u64, Vec<Selected>)>> = selected
            .iter()
            .zip(&chunks.dims)
            .map(|(all, &size)| {
                all.chunk_by(|a, b| a.1 / size == b.1 / size)
                    .map(|part| {
                        let start = part[0].1 / size * size;
                        let part = part.iter().map(|&(i, at)| (i, at - start));
                        (start, part.collect())
                    })
                    .collect()
            })
            .collect();

        let mut records = Vec::new();
        for parts in product_ref(&grid) {
            let offsets: Vec<u64> = parts.iter().map(|p| p.0).collect();
            let is_whole = parts
                .iter()
                .zip(&chunks.dims)
                .zip(&self.info.dims)
                .all(|((part, &size), &n)| part.1.len() as u64 == size.min(n - part.0));
            let old = self.known.as_ref().and_then(|k| k.get(&offsets));
            let mut values = match old {
                Some(old) if !is_whole => self.decode(changes, old, &chunks)?,
                _ => limits::alloc_filled(chunks.bytes, self.info.stored_fill.as_deref(), None)?,
            };
            let parts: Vec<&[Selected]> = parts.iter().map(|p| p.1.as_slice()).collect();
            scatter(
                data,
                &counts,
                &mut values,
                &chunks.dims,
                &parts,
                self.elem_size,
            )?;

            let partial = is_partial(&offsets, &chunks.dims, &self.info.dims);
            let mut filter_mask = 0;
            if has_filters && !(partial && chunks.partial_unfiltered) {
                (values, filter_mask) = encode_chunk(&values, &self.info.filters)?;
            } else if let Some(old) = old.filter(|o| o.size as usize == values.len()) {
                changes.write(old.address, &values)?;
                continue;
            }
            records.push(ChunkRecord {
                address: changes.append(&values)?,
                size: chunk_size(values.len())?,
                filter_mask,
                offsets,
            });
        }
        self.store(changes, records)
    }

    /// The values of a stored chunk.
    fn decode(
        &self,
        changes: &Changes<'_>,
        record: &ChunkRecord,
        chunks: &Chunks,
    ) -> Result<Vec<u8>, OxiH5Error> {
        let stored = changes.read(record.address, record.size as usize)?;
        let partial = is_partial(&record.offsets, &chunks.dims, &self.info.dims);
        let values =
            if self.info.filters.filters.is_empty() || (partial && chunks.partial_unfiltered) {
                stored
            } else {
                apply_pipeline_sized(
                    &stored,
                    &self.info.filters,
                    record.filter_mask,
                    self.elem_size,
                    Some(chunks.bytes),
                )?
            };
        if values.len() < chunks.bytes {
            return Err(OxiH5Error::Corrupted(format!(
                "the chunk at {:?} has {} bytes instead of {}",
                record.offsets,
                values.len(),
                chunks.bytes
            )));
        }
        Ok(values)
    }
}

fn chunk_size(len: usize) -> Result<u32, OxiH5Error> {
    u32::try_from(len).map_err(|_| OxiH5Error::Format(format!("a chunk of {len} bytes")))
}

/// Whether the chunk at `offsets` reaches over the edge of the dataset.
fn is_partial(offsets: &[u64], chunk_dims: &[u64], dims: &[u64]) -> bool {
    offsets
        .iter()
        .zip(chunk_dims)
        .zip(dims)
        .any(|((o, c), n)| o + c > *n)
}

/// All ways to pick one item from each list, the last list running fastest.
fn product_ref<T>(lists: &[Vec<T>]) -> impl Iterator<Item = Vec<&T>> {
    let total = lists.iter().map(Vec::len).product();
    (0..total).map(move |mut n: usize| {
        let mut picked: Vec<&T> = lists
            .iter()
            .rev()
            .map(|list| {
                let item = &list[n % list.len()];
                n /= list.len();
                item
            })
            .collect();
        picked.reverse();
        picked
    })
}

fn product(lists: &[Vec<u64>]) -> impl Iterator<Item = Vec<u64>> + '_ {
    product_ref(lists).map(|p| p.into_iter().copied().collect())
}

/// Call `run(from, to, n)` for each run of `n` elements that are neighbours both
/// among the selected ones and in a block of the shape `dims`.
fn for_each_run(
    counts: &[u64],
    dims: &[u64],
    selected: &[&[Selected]],
    mut run: impl FnMut(u64, u64, u64) -> Result<(), OxiH5Error>,
) -> Result<(), OxiH5Error> {
    let Some((last, outer)) = selected.split_last() else {
        return run(0, 0, 1);
    };
    let runs: Vec<(u64, u64, u64)> = last
        .chunk_by(|a, b| a.1 + 1 == b.1)
        .map(|r| (r[0].0, r[0].1, r.len() as u64))
        .collect();
    let row = |at: &[u64], shape: &[u64]| {
        at.iter().zip(shape).fold(0, |acc, (a, n)| acc * n + a) * shape[shape.len() - 1]
    };
    let total: usize = outer.iter().map(|s| s.len()).product();
    let mut from = vec![0; outer.len()];
    let mut to = vec![0; outer.len()];
    for n in 0..total {
        let mut n = n;
        for d in (0..outer.len()).rev() {
            (from[d], to[d]) = outer[d][n % outer[d].len()];
            n /= outer[d].len();
        }
        let (from, to) = (row(&from, counts), row(&to, dims));
        for &(a, b, len) in &runs {
            run(from + a, to + b, len)?;
        }
    }
    Ok(())
}

/// Copy selected elements from `data` into a block of the shape `dims`.
fn scatter(
    data: &[u8],
    counts: &[u64],
    out: &mut [u8],
    dims: &[u64],
    selected: &[&[Selected]],
    size: usize,
) -> Result<(), OxiH5Error> {
    for_each_run(counts, dims, selected, |from, to, n| {
        let (from, to, n) = (from as usize * size, to as usize * size, n as usize * size);
        out.get_mut(to..to + n)
            .zip(data.get(from..from + n))
            .map(|(out, data)| out.copy_from_slice(data))
            .ok_or(OxiH5Error::DataTruncated)
    })
}
