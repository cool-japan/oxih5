//! What a dataset is, without its values, and reading the values from there.

use std::path::{Component, Path};

use oxih5_core::{Attribute, Dataset, Dtype, FilterPipeline, OxiH5Error};
use oxih5_format::chunked::{self, ChunkSliceParams, DatasetShape};
use oxih5_format::external_files::{parse_external_files, ExternalFile};
use oxih5_format::message::{self, LayoutInfo};
use oxih5_format::numbers::StoredNumbers;
use oxih5_format::values::Value;
use oxih5_format::{chunked_hyperslab, header, limits, values, Hyperslab};

use crate::file::ExternalData;
use crate::reader::read_attributes;
use crate::virtual_dataset::{Memo, VirtualLayout};
use crate::File;

/// How the values of a dataset are stored.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StorageLayout {
    /// In the dataset's object header.
    Compact,
    /// In one piece.
    Contiguous,
    /// In one piece or several, in files without HDF5 structure.
    External,
    /// In chunks of this shape.
    Chunked(Vec<usize>),
    /// In other datasets.
    Virtual,
}

/// Where one chunk of a dataset is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkLocation {
    /// Position of the chunk's first element in the dataset.
    pub offset: Vec<u64>,
    /// Position of the chunk's first byte in the file.
    pub address: u64,
    /// Number of bytes stored.
    pub size: u64,
    /// Bit `i` is set when the chunk did not go through filter `i`.
    pub filter_mask: u32,
}

/// Shape, datatype and storage of a dataset.
///
/// [`File::dataset_info`] reads it from the dataset's object header, however
/// large the dataset is and whether or not its values can be read.
#[derive(Debug, Clone)]
pub struct DatasetInfo {
    pub(crate) shape: Vec<usize>,
    pub(crate) dims: Vec<u64>,
    pub(crate) max_dims: Option<Vec<u64>>,
    pub(crate) dtype: Dtype,
    pub(crate) fill_value: Option<Vec<u8>>,
    /// The fill value as chunks have it; see `reduced`.
    pub(crate) stored_fill: Option<Vec<u8>>,
    pub(crate) filters: FilterPipeline,
    pub(crate) layout: LayoutInfo,
    pub(crate) external: Vec<ExternalFile>,
    pub(crate) sources: Option<VirtualLayout>,
    pub(crate) attributes: Vec<Attribute>,
    /// Numbers that are stored in an unusual form. They are given out as
    /// ordinary ones.
    pub(crate) reduced: Option<StoredNumbers>,
}

impl DatasetInfo {
    /// Read the object header at `address`; errors call the dataset `name`.
    pub(crate) fn read(file: &File, address: u64, name: &str) -> Result<Self, OxiH5Error> {
        Self::read_with(file, address, name, &Memo::default())
    }

    pub(crate) fn read_with(
        file: &File,
        address: u64,
        name: &str,
        memo: &Memo,
    ) -> Result<Self, OxiH5Error> {
        let mut dataspace = None;
        let mut dtype = None;
        let mut reduced = None;
        let mut layout = None;
        let mut filters = FilterPipeline {
            filters: Vec::new(),
        };
        let mut fill_value = None;
        let mut old_fill_value = None;
        let mut external = Vec::new();
        for m in header::parse_messages(&file.data, address)? {
            match m.msg_type {
                0x0001 => dataspace = Some(message::parse_dataspace(&m.data)?),
                0x0003 => {
                    dtype = Some(message::parse_datatype(&m.data)?.dtype);
                    reduced = StoredNumbers::find(&m.data)?;
                }
                // Before HDF5 1.6: size 4, value.
                0x0004 => {
                    old_fill_value = m
                        .data
                        .get(..4)
                        .map(|n| u32::from_le_bytes([n[0], n[1], n[2], n[3]]) as usize)
                        .and_then(|n| m.data.get(4..4usize.checked_add(n)?))
                        .map(<[u8]>::to_vec);
                }
                0x0005 => fill_value = message::parse_fill_value(&m.data)?,
                0x0007 => external = parse_external_files(&file.data, &m.data)?,
                0x0008 => layout = Some(message::parse_layout(&m.data)?),
                0x000B => filters = message::parse_filter_pipeline(&m.data)?,
                _ => {}
            }
        }
        let missing =
            |what: &str| OxiH5Error::Format(format!("no {what} message in dataset '{name}'"));
        let dataspace = dataspace.ok_or_else(|| missing("dataspace"))?;
        let dtype = dtype.ok_or_else(|| missing("datatype"))?;
        let mut layout = layout.ok_or_else(|| missing("layout"))?;
        if let Some(size) = dtype.stored_size() {
            layout.complete(&dataspace.dims, size)?;
        }

        let mut dims = dataspace.dims;
        let sources = match layout {
            LayoutInfo::VirtualDataset {
                heap_address,
                heap_index,
            } => {
                let sources = VirtualLayout::read(file, heap_address, heap_index, &dims, memo)?;
                dims.clone_from(&sources.dims);
                Some(sources)
            }
            _ => None,
        };
        let shape = dims
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| {
                OxiH5Error::Format(format!("dataset '{name}': shape {dims:?} is too large"))
            })?;
        // A fill value of another size describes no element.
        let stored_fill = fill_value
            .or(old_fill_value)
            .filter(|f| Some(f.len()) == dtype.stored_size());
        let mut fill_value = stored_fill.clone();
        if let (Some(reduced), Some(fill)) = (&reduced, &mut fill_value) {
            // Reading an element that has this value is an error; the rest of
            // the dataset is not affected.
            if reduced.widen(fill).is_err() {
                fill_value = None;
            }
        }
        Ok(DatasetInfo {
            shape,
            dims,
            max_dims: dataspace.max_dims,
            dtype,
            fill_value,
            stored_fill,
            filters,
            layout,
            external,
            sources,
            attributes: read_attributes(&file.data, address)?,
            reduced,
        })
    }

    /// Number of elements in each dimension.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(crate) fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Largest size of each dimension, `u64::MAX` for one without a limit.
    /// `None` when the dataset cannot be resized.
    pub fn max_dims(&self) -> Option<&[u64]> {
        self.max_dims.as_deref()
    }

    /// Datatype of the elements.
    pub fn dtype(&self) -> &Dtype {
        &self.dtype
    }

    /// Bytes of the value that elements have which were never written, `None`
    /// when the file states none; they read as zeros then. Also `None` for a
    /// float of an unusual layout that has no ordinary counterpart; reading such
    /// elements is an error.
    pub fn fill_value(&self) -> Option<&[u8]> {
        self.fill_value.as_deref()
    }

    /// Filters that each chunk goes through when it is written, in that order.
    pub fn filters(&self) -> &FilterPipeline {
        &self.filters
    }

    /// Attributes of the dataset.
    pub fn attributes(&self) -> &[Attribute] {
        &self.attributes
    }

    /// How the values are stored.
    pub fn layout(&self) -> StorageLayout {
        match &self.layout {
            LayoutInfo::Compact { .. } => StorageLayout::Compact,
            LayoutInfo::Contiguous { .. } if self.external.is_empty() => StorageLayout::Contiguous,
            LayoutInfo::Contiguous { .. } => StorageLayout::External,
            // The last entry is the element size.
            LayoutInfo::Chunked { chunk_dims, .. } => StorageLayout::Chunked(
                chunk_dims
                    .iter()
                    .take(self.dims.len())
                    .map(|&d| d as usize)
                    .collect(),
            ),
            LayoutInfo::VirtualDataset { .. } => StorageLayout::Virtual,
        }
    }

    pub(crate) fn elem_size(&self) -> Result<usize, OxiH5Error> {
        self.dtype.stored_size().filter(|&n| n > 0).ok_or_else(|| {
            OxiH5Error::Format(format!(
                "datatype {} has no usable element size",
                self.dtype
            ))
        })
    }

    fn dataset_shape(&self) -> DatasetShape<'_> {
        DatasetShape {
            dims: &self.dims,
            max_dims: self.max_dims.as_deref(),
        }
    }

    fn with_data(self, mut data: Vec<u8>, shape: Vec<usize>) -> Result<Dataset, OxiH5Error> {
        // Whoever follows the references would take what is there for ordinary
        // numbers.
        if self
            .reduced
            .as_ref()
            .is_some_and(StoredNumbers::in_sequences)
        {
            return Err(OxiH5Error::NotImplemented(
                "references to variable-length sequences of numbers in an unusual form; \
                 dataset_values reads the numbers"
                    .into(),
            ));
        }
        self.widen(&mut data)?;
        Ok(Dataset {
            data,
            shape,
            dtype: self.dtype,
            attributes: self.attributes,
            max_dims: self.max_dims,
        })
    }

    /// Make ordinary numbers of those that are stored in another form. A virtual
    /// dataset gets them from its sources.
    fn widen(&self, data: &mut [u8]) -> Result<(), OxiH5Error> {
        if let (Some(reduced), None) = (&self.reduced, &self.sources) {
            reduced.widen(data)?;
        }
        Ok(())
    }

    /// Read all elements, all numbers as ordinary ones.
    pub(crate) fn read_elements(&self, file: &File, memo: &Memo) -> Result<Vec<u8>, OxiH5Error> {
        let mut data = self.read_bytes_with(file, memo)?;
        self.widen(&mut data)?;
        Ok(data)
    }

    /// Read all elements as they are stored, in the dataset's own datatype.
    pub(crate) fn read_bytes(&self, file: &File) -> Result<Vec<u8>, OxiH5Error> {
        self.read_bytes_with(file, &Memo::default())
    }

    pub(crate) fn read_bytes_with(&self, file: &File, memo: &Memo) -> Result<Vec<u8>, OxiH5Error> {
        let max = file.chunk_cache.max_read_bytes();
        let fill = self.stored_fill.as_deref();
        match &self.layout {
            LayoutInfo::Contiguous { data_size: 0, .. } if self.external.is_empty() => {
                Ok(Vec::new())
            }
            LayoutInfo::Contiguous {
                data_address,
                data_size,
            } => {
                let len = limits::byte_len(&self.dims, self.elem_size()?)?;
                if !self.external.is_empty() {
                    return self.read_external(file, limits::alloc_filled(len, None, max)?);
                }
                // Space is allocated by the first write.
                if *data_address == u64::MAX {
                    return limits::alloc_filled(len, fill, max);
                }
                usize::try_from(*data_address)
                    .ok()
                    .zip(usize::try_from(*data_size).ok())
                    .and_then(|(at, n)| file.data.get(at..at.checked_add(n)?))
                    .map(<[u8]>::to_vec)
                    .ok_or_else(|| {
                        OxiH5Error::Format(format!(
                            "data at {data_address}+{data_size} exceeds file size {}",
                            file.data.len()
                        ))
                    })
            }
            LayoutInfo::Compact { data } => Ok(data.clone()),
            LayoutInfo::Chunked { .. } => chunked::read_chunked(
                &file.data,
                &self.layout,
                &self.filters,
                self.dataset_shape(),
                self.elem_size()?,
                fill,
                Some(&file.chunk_cache),
            ),
            LayoutInfo::VirtualDataset { .. } => match &self.sources {
                Some(sources) => {
                    // The sources give ordinary numbers.
                    let fill = self.fill_value.as_deref();
                    if let (None, Some(reduced), Some(stored)) =
                        (fill, &self.reduced, &self.stored_fill)
                    {
                        reduced.widen(&mut stored.clone())?;
                    }
                    sources.read_bytes(&self.dtype, self.elem_size()?, fill, max, memo)
                }
                None => Err(OxiH5Error::Format("virtual dataset without sources".into())),
            },
        }
    }

    /// Fill `out` from the external files. What they do not have stays zero.
    fn read_external(&self, file: &File, mut out: Vec<u8>) -> Result<Vec<u8>, OxiH5Error> {
        use std::io::{Read, Seek, SeekFrom};

        let mut rest = out.as_mut_slice();
        for part in &self.external {
            let n = usize::try_from(part.size)
                .unwrap_or(usize::MAX)
                .min(rest.len());
            let (mut piece, after) = rest.split_at_mut(n);
            rest = after;
            let mut source = open_external(file, &part.name)?;
            source.seek(SeekFrom::Start(part.offset))?;
            while !piece.is_empty() {
                match source.read(piece)? {
                    0 => break,
                    n => piece = &mut piece[n..],
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn into_dataset(self, file: &File) -> Result<Dataset, OxiH5Error> {
        let data = self.read_bytes(file)?;
        let shape = self.shape.clone();
        self.with_data(data, shape)
    }

    /// Read a range of each dimension. Of a chunked dataset, only the chunks
    /// there are decoded.
    pub(crate) fn into_slice(
        self,
        file: &File,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<Dataset, OxiH5Error> {
        let inside = !ranges.is_empty()
            && ranges.len() == self.shape.len()
            && ranges.iter().zip(&self.shape).all(|(r, &n)| r.end <= n);
        if !(inside && matches!(self.layout, LayoutInfo::Chunked { .. })) {
            return self.into_dataset(file)?.slice(ranges);
        }
        let wide: Vec<_> = ranges
            .iter()
            .map(|r| r.start as u64..r.end as u64)
            .collect();
        let data = chunked::read_chunked_slice(
            &file.data,
            &self.layout,
            &self.filters,
            self.dataset_shape(),
            self.slice_params()?,
            &wide,
            Some(&file.chunk_cache),
        )?;
        let shape = ranges.iter().map(ExactSizeIterator::len).collect();
        self.with_data(data, shape)
    }

    /// Read a strided selection. Of a chunked dataset, only the chunks with
    /// selected elements are decoded.
    pub(crate) fn into_hyperslab(
        self,
        file: &File,
        selection: &Hyperslab,
    ) -> Result<Dataset, OxiH5Error> {
        let shape = selection
            .output_shape()
            .iter()
            .map(|&n| n as usize)
            .collect();
        let inside = !self.dims.is_empty()
            && selection.dims.len() == self.dims.len()
            && selection
                .bounding_ranges()
                .iter()
                .zip(&self.dims)
                .all(|(r, &n)| r.end <= n);
        let data = if inside && matches!(self.layout, LayoutInfo::Chunked { .. }) {
            chunked_hyperslab::read_chunked_hyperslab(
                &file.data,
                &self.layout,
                &self.filters,
                self.dataset_shape(),
                self.slice_params()?,
                selection,
                Some(&file.chunk_cache),
            )?
        } else {
            chunked_hyperslab::gather_hyperslab_contiguous(
                &self.read_bytes(file)?,
                &self.dims,
                selection,
                self.elem_size()?,
            )?
        };
        self.with_data(data, shape)
    }

    fn slice_params(&self) -> Result<ChunkSliceParams<'_>, OxiH5Error> {
        Ok(ChunkSliceParams {
            elem_size: self.elem_size()?,
            fill_value: self.stored_fill.as_deref(),
        })
    }

    pub(crate) fn chunk_locations(&self, file: &File) -> Result<Vec<ChunkLocation>, OxiH5Error> {
        let chunks = chunked::stored_chunks(
            &file.data,
            &self.layout,
            self.dataset_shape(),
            self.elem_size()?,
            Some(&file.chunk_cache),
        )?;
        Ok(chunks
            .iter()
            .map(|c| ChunkLocation {
                offset: c.offsets.iter().copied().take(self.dims.len()).collect(),
                address: c.address.saturating_add(file.data.user_block_size()),
                size: c.size.into(),
                filter_mask: c.filter_mask,
            })
            .collect())
    }

    /// Read a dataset of strings, of fixed or variable length.
    pub(crate) fn into_strings(self, file: &File) -> Result<Vec<String>, OxiH5Error> {
        self.into_strings_with(file, &Memo::default())
    }

    fn into_strings_with(self, file: &File, memo: &Memo) -> Result<Vec<String>, OxiH5Error> {
        match &self.dtype {
            Dtype::String {
                fixed_len: None, ..
            } => {}
            Dtype::String {
                fixed_len: Some(_), ..
            } => return self.into_dataset(file)?.as_string(),
            _ => return Err(OxiH5Error::TypeMismatch),
        }
        if let Some(sources) = &self.sources {
            let max = file.chunk_cache.max_read_bytes();
            return sources.read_values(max, memo, |source, file| {
                source.clone().into_strings_with(file, memo)
            });
        }
        let dataset = self.into_dataset(file)?;
        values::decode_vlen_strings(&file.data, &dataset.data, dataset.len())
    }

    /// Read a dataset of any type.
    pub(crate) fn into_values(self, file: &File, memo: &Memo) -> Result<Vec<Value>, OxiH5Error> {
        let sources = match &self.sources {
            // Addresses in the elements are those of the source files.
            Some(sources) if self.dtype.contains_vlen() => sources,
            _ => {
                let data = self.read_elements(file, memo)?;
                let stored = self.reduced.as_ref();
                return values::decode_stored_values(&file.data, &data, &self.dtype, stored);
            }
        };
        let max = file.chunk_cache.max_read_bytes();
        let read = sources.read_values(max, memo, |source, file| {
            let values = source.clone().into_values(file, memo)?;
            Ok(values.into_iter().map(Some).collect())
        })?;
        // An element of zeros has empty strings and sequences.
        let zeros = vec![0; self.elem_size()?];
        let missing = values::decode_values(&file.data, &zeros, &self.dtype)?;
        Ok(read
            .into_iter()
            .filter_map(|v: Option<Value>| v.or_else(|| missing.first().cloned()))
            .collect())
    }

    /// Read a dataset of variable-length sequences.
    pub(crate) fn into_sequences(self, file: &File) -> Result<Vec<Value>, OxiH5Error> {
        self.into_sequences_with(file, &Memo::default())
    }

    fn into_sequences_with(self, file: &File, memo: &Memo) -> Result<Vec<Value>, OxiH5Error> {
        if !matches!(self.dtype, Dtype::VarLen { .. }) {
            return Err(OxiH5Error::TypeMismatch);
        }
        if let Some(sources) = &self.sources {
            let max = file.chunk_cache.max_read_bytes();
            let read = sources.read_values(max, memo, |source, file| {
                let values = source.clone().into_sequences_with(file, memo)?;
                Ok(values.into_iter().map(Some).collect())
            })?;
            let empty = || Value::Sequence(Vec::new());
            return Ok(read
                .into_iter()
                .map(|v: Option<Value>| v.unwrap_or_else(empty))
                .collect());
        }
        self.into_values(file, memo)
    }
}

/// Open a file with values, if this file may name it.
fn open_external(file: &File, name: &str) -> Result<std::fs::File, OxiH5Error> {
    let not_found = |path: &Path, e: std::io::Error| {
        OxiH5Error::NotFound(format!("external data file '{}': {e}", path.display()))
    };
    let beside = file.source_dir.join(name);
    if file.external_data == ExternalData::Anywhere {
        // libhdf5 looks in the current directory, which finds a file next to
        // this one only when it is the same.
        return std::fs::File::open(&beside)
            .or_else(|_| std::fs::File::open(name))
            .map_err(|e| not_found(&beside, e));
    }
    let refused = |why: &str| {
        Err(OxiH5Error::NotImplemented(format!(
            "external data file '{name}' {why}; File::with_external_data_anywhere allows it"
        )))
    };
    if file.external_data == ExternalData::Nowhere {
        return refused("of a file whose own directory is not known");
    }
    // Before anything is looked up, so that the error does not tell which files
    // exist elsewhere.
    let inside = Path::new(name)
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    if !inside {
        return refused("is outside the directory of the HDF5 file");
    }
    let dir = if file.source_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        &file.source_dir
    };
    let dir = dir.canonicalize().map_err(|e| not_found(dir, e))?;
    let path = beside.canonicalize().map_err(|e| not_found(&beside, e))?;
    if !path.starts_with(&dir) {
        return refused("is outside the directory of the HDF5 file");
    }
    std::fs::File::open(&path).map_err(|e| not_found(&path, e))
}
