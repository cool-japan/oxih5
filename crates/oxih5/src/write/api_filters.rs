//! `FileWriter` filter/compression and chunking entry points.
//!
//! HDF5 can only filter chunked data, so every `set_*` filter method converts a
//! contiguous dataset to chunked storage as it composes the filter pipeline.
//! The filters may be set in any order; the canonical on-disk order (scale-offset
//! or n-bit, shuffle, deflate or szip, fletcher32) is settled by
//! [`super::pipeline`].  [`FileWriter::set_chunking`] tiles a dataset with a
//! **fixed** maxshape, the tiled counterpart of
//! [`FileWriter::create_dataset_unlimited`], and
//! [`FileWriter::set_max_shape`] lets it grow.  See [`super`] for the overview.

use oxih5_core::OxiH5Error;

use super::chunked::chunk_shape_of;
use super::elem::compact_layout_data;
use super::pipeline;
use super::tree::{dataset_mut, DatasetDesc, Filter, MaxShape, Storage};
use super::{FileWriter, MAX_DEFLATE_LEVEL};

/// What [`FileWriter::set_scaleoffset`] keeps of each element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScaleOffset {
    /// Integers, with as many bits as each chunk's range needs. Lossless; what
    /// h5py does for `scaleoffset=True` or `0`.
    IntegerAuto,
    /// Integers, with this many bits (at least 1) for the distance from the
    /// chunk's smallest element. Elements further away are **lost**: they read
    /// back as other numbers, and one at the largest distance that the bits
    /// can express reads back as the fill value. All the bits that an element has store the chunk
    /// as it is.
    IntegerBits(u32),
    /// Floats, rounded to this many digits after the decimal point (h5py's
    /// `scaleoffset=n`).
    DecimalDigits(u32),
}

/// How [`FileWriter::set_szip`] codes a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SzipCoding {
    /// Differences between neighbours, for smooth data (`H5_SZIP_NN_OPTION_MASK`,
    /// h5py's `'nn'`).
    NearestNeighbor,
    /// The elements themselves, for data without a trend
    /// (`H5_SZIP_EC_OPTION_MASK`, h5py's `'ec'`).
    EntropyCoding,
}

/// Reject a dataset that cannot carry chunked storage or a filter pipeline.
///
/// A compact dataset is part of its object header, and a scalar one has no
/// chunked dataspace for a tile or a filter to attach to. Both are refused
/// before any storage is converted, so a rejected call leaves the dataset
/// exactly as it was.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` naming `what` and `path`.
fn ensure_filterable(ds: &DatasetDesc, what: &str, path: &str) -> Result<(), OxiH5Error> {
    if ds.virtual_mapping().is_some() {
        return Err(OxiH5Error::Format(format!(
            "{what}('{path}'): a virtual dataset has no data of its own to tile or filter"
        )));
    }
    if compact_layout_data(&ds.attrs).is_some() {
        return Err(OxiH5Error::Format(format!(
            "{what}('{path}'): a compact dataset cannot be tiled or filtered — its data is part \
             of the object header"
        )));
    }
    if ds.shape.is_empty() {
        // A scalar (0-dimensional) dataset has no chunked dataspace, so a filter
        // — which HDF5 records only per chunk — has nowhere to live.  Fail fast
        // here rather than convert it to an illegal chunked scalar whose only
        // symptom is a distant "chunked storage needs at least one dimension"
        // error at `build`.
        return Err(OxiH5Error::Format(format!(
            "{what}('{path}'): a scalar (0-dimensional) dataset cannot be tiled or filtered — \
             HDF5 chunked storage has no scalar form"
        )));
    }
    Ok(())
}

/// Convert a contiguous dataset to single-chunk storage so a filter can attach,
/// leaving an already-chunked dataset's geometry and unlimited flag untouched.
fn ensure_chunked(ds: &mut DatasetDesc) {
    if ds.chunked().is_none() {
        ds.storage = Storage::Chunked {
            // Empty means "one chunk, the whole dataset": the geometry is
            // completed from the shape by `chunked::chunk_shape_of`, which is
            // also what keeps a zero-length dimension from becoming a zero chunk
            // extent.
            chunk_shape: Vec::new(),
            max_shape: MaxShape::Fixed,
        };
    }
}

/// Add a filter to `ds` with `change`, converting it to chunked storage.
///
/// Where a filter depends on the datatype or the chunk shape, both are checked
/// against it; a refused change leaves no trace.
///
/// # Errors
///
/// As [`ensure_filterable`], and those of the checks.
fn change_filter(
    ds: &mut DatasetDesc,
    what: &str,
    path: &str,
    change: impl FnOnce(&mut Filter),
) -> Result<(), OxiH5Error> {
    ensure_filterable(ds, what, path)?;
    let previous = (ds.storage.clone(), ds.filter);
    ensure_chunked(ds);
    change(ds.filter.get_or_insert_with(Filter::default));
    check_filters(ds).inspect_err(|_| (ds.storage, ds.filter) = previous)
}

/// Check the datatype and chunk shape of `ds` where its filters depend on them.
///
/// # Errors
///
/// `OxiH5Error::Format` from the chunk geometry or the filter.
fn check_filters(ds: &DatasetDesc) -> Result<(), OxiH5Error> {
    if ds.filter.is_some_and(|f| f.needs_datatype()) {
        pipeline::resolve(ds, &chunk_shape_of(ds)?)?;
    }
    Ok(())
}

impl FileWriter {
    // -----------------------------------------------------------------------
    // W1e / W2: the filter pipeline
    // -----------------------------------------------------------------------

    /// Compress a dataset's data with the DEFLATE filter.
    ///
    /// `level` is the zlib compression level: `0` stores, `6` is what libhdf5
    /// and h5py use by default, `9` compresses hardest.  Reading the file back
    /// needs no cooperation from the caller — the level is recorded in the
    /// dataset's filter pipeline message, and h5py reports it as
    /// `dset.compression == 'gzip'` with `dset.compression_opts == level`.
    ///
    /// HDF5 can only filter **chunked** data, because a filter changes the byte
    /// count and only a chunk index has anywhere to record the new one.  This
    /// therefore converts a contiguous dataset to chunked storage as it sets
    /// the filter, which is also what `h5py`'s `compression=` argument does.
    /// The dataset becomes one chunk covering its whole extent unless it was
    /// already tiled — by [`create_dataset_unlimited`](Self::create_dataset_unlimited)
    /// or [`set_chunking`](Self::set_chunking) — in which case each existing
    /// chunk is compressed on its own, which is what lets a reader decompress
    /// one without touching the rest.  Composes with
    /// [`set_shuffle`](Self::set_shuffle) and
    /// [`set_fletcher32`](Self::set_fletcher32) in any call order.
    ///
    /// Compression is not free below roughly 8 KB of data: a chunked dataset
    /// carries a fixed-width chunk index of `chunked::chunk_node_size` bytes
    /// — 2096 for a 1-D dataset — which a small dataset will not save back.
    ///
    /// ```no_run
    /// use oxih5::FileWriter;
    /// let path = std::env::temp_dir().join("compressed.h5");
    /// let mut w = FileWriter::new();
    /// w.write_dataset_f64("readings", &[0.0; 4096], &[4096]).unwrap();
    /// w.set_deflate("readings", 6).unwrap();
    /// w.build(&path).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` if `path` is malformed or names a group, if `level`
    /// is above 9, or if the dataset is scalar (0-dimensional), compact or
    /// virtual, none of which has chunks to filter, or is stored with [`set_szip`](Self::set_szip).
    pub fn set_deflate(&mut self, path: &str, level: u8) -> Result<(), OxiH5Error> {
        if level > MAX_DEFLATE_LEVEL {
            return Err(OxiH5Error::Format(format!(
                "set_deflate('{path}'): compression level {level} out of range \
                 (expected 0..={MAX_DEFLATE_LEVEL})"
            )));
        }
        let ds = dataset_mut(&mut self.root, path)?;
        change_filter(ds, "set_deflate", path, |filter| {
            filter.deflate = Some(level)
        })
    }

    /// Apply the SHUFFLE filter (HDF5 filter id 2) to a dataset.
    ///
    /// Shuffle transposes a chunk's bytes so the *i*-th byte of every element is
    /// grouped together, clustering the high-order bytes that tend to repeat
    /// across neighbouring samples — which lets a following DEFLATE find longer
    /// runs.  On its own it changes nothing a reader sees; paired with
    /// [`set_deflate`](Self::set_deflate) it reproduces h5py's
    /// `shuffle=True, compression='gzip'`, the standard NetCDF-4 integer/float
    /// compression combo, and is encoded as two filter descriptions (shuffle
    /// then deflate) in the pipeline message regardless of the order the two
    /// methods are called.
    ///
    /// Like every filter this needs chunked storage, so it converts a contiguous
    /// dataset to a single chunk and leaves an already-tiled dataset's geometry
    /// untouched.
    ///
    /// ```no_run
    /// use oxih5::FileWriter;
    /// let path = std::env::temp_dir().join("shuffled.h5");
    /// let mut w = FileWriter::new();
    /// w.write_dataset_i32("v", &(0..4096).collect::<Vec<_>>(), &[4096]).unwrap();
    /// w.set_shuffle("v").unwrap();
    /// w.set_deflate("v", 6).unwrap();
    /// w.build(&path).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` if `path` is malformed or names a group, if the
    /// dataset is scalar (0-dimensional), compact or virtual.
    pub fn set_shuffle(&mut self, path: &str) -> Result<(), OxiH5Error> {
        let ds = dataset_mut(&mut self.root, path)?;
        change_filter(ds, "set_shuffle", path, |filter| filter.shuffle = true)
    }

    /// Attach the FLETCHER32 filter (HDF5 filter id 3) to a dataset.
    ///
    /// Fletcher-32 appends a 4-byte checksum to every chunk, so a reader can
    /// detect a corrupted chunk before it uses the data; h5py verifies the
    /// checksum natively and errors on a mismatch.  It is placed last in the
    /// pipeline, after any shuffle and deflate, so the checksum covers the exact
    /// bytes stored on disk.  Composes with the other two filters in any order.
    ///
    /// Like every filter this needs chunked storage, so it converts a contiguous
    /// dataset to a single chunk and leaves an already-tiled dataset's geometry
    /// untouched.
    ///
    /// ```no_run
    /// use oxih5::FileWriter;
    /// let path = std::env::temp_dir().join("checksummed.h5");
    /// let mut w = FileWriter::new();
    /// w.write_dataset_f64("v", &[1.0; 1024], &[1024]).unwrap();
    /// w.set_fletcher32("v").unwrap();
    /// w.build(&path).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` if `path` is malformed or names a group, if the
    /// dataset is scalar (0-dimensional), compact or virtual.
    pub fn set_fletcher32(&mut self, path: &str) -> Result<(), OxiH5Error> {
        let ds = dataset_mut(&mut self.root, path)?;
        change_filter(ds, "set_fletcher32", path, |filter| {
            filter.fletcher32 = true
        })
    }

    // -----------------------------------------------------------------------
    // W2 / G010: fixed-maxshape tiling
    // -----------------------------------------------------------------------

    /// Tile a dataset into chunks of `chunk_shape` with a **fixed** maxshape.
    ///
    /// This is the tiled counterpart of
    /// [`create_dataset_unlimited`](Self::create_dataset_unlimited): it cuts the
    /// dataset into `ceil(shape[d] / chunk_shape[d])` chunks along each
    /// dimension, exactly like that method, but its dimensions stay **bounded**
    /// — the dataspace records `maxshape == shape` with no unlimited dimension,
    /// so h5py reports `dset.maxshape == dset.shape` rather than an unintended
    /// `(None, …)`.  It is what lets a tiled *and* compressed dataset (call
    /// [`set_deflate`](Self::set_deflate) afterwards) keep a fixed shape, which a
    /// geo raster or any bounded array wants.
    ///
    /// A **shorter** `chunk_shape` is completed from the shape, so `&[]` means
    /// "one chunk, the whole dataset" and `&[2]` over a shape of `[6, 4]` means
    /// `[2, 4]` — the same completion `create_dataset_unlimited` uses.  Because
    /// the shape is fixed, a chunk extent may not exceed its dimension (libhdf5
    /// rejects a chunk larger than a bounded dimension); an unlimited dataset
    /// exempts only its growth dimension from that rule, and
    /// [`set_max_shape`](Self::set_max_shape), called **before**, lets a chunk
    /// be as large as the maximum it states.
    ///
    /// ```no_run
    /// use oxih5::FileWriter;
    /// let path = std::env::temp_dir().join("tiled_fixed.h5");
    /// let mut w = FileWriter::new();
    /// w.write_dataset_i32("raster", &(0..64).collect::<Vec<_>>(), &[8, 8]).unwrap();
    /// w.set_chunking("raster", &[4, 4]).unwrap();  // 4 tiles, fixed 8×8 maxshape
    /// w.set_deflate("raster", 6).unwrap();
    /// w.build(&path).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` if `path` is malformed or names a group, if the
    /// dataset is scalar, compact or virtual, if `chunk_shape` has
    /// more dimensions than the dataspace, holds a 0, or carries a chunk extent
    /// larger than its (fixed) dimension, or if a filter that is already set
    /// cannot work on such chunks.
    pub fn set_chunking(&mut self, path: &str, chunk_shape: &[usize]) -> Result<(), OxiH5Error> {
        let ds = dataset_mut(&mut self.root, path)?;
        ensure_filterable(ds, "set_chunking", path)?;
        let max_shape = match ds.max_shape() {
            explicit @ MaxShape::Explicit(_) => explicit.clone(),
            _ => MaxShape::Fixed,
        };
        // Commit the new tiling, then validate it against the canonical geometry
        // checker; on any complaint restore the previous storage so a refused
        // call leaves no trace, exactly as the dataset creators promise.
        let previous = std::mem::replace(
            &mut ds.storage,
            Storage::Chunked {
                chunk_shape: chunk_shape.to_vec(),
                max_shape,
            },
        );
        if let Err(err) = chunk_shape_of(ds).and_then(|_| check_filters(ds)) {
            ds.storage = previous;
            return Err(err);
        }
        Ok(())
    }

    /// State how far a dataset can grow, as h5py's `maxshape=` does.
    ///
    /// `max_shape` has one entry per dimension: `None` for one that can grow
    /// without a limit, or its largest extent. Any number of dimensions may be
    /// unlimited. HDF5 programs can then resize the dataset in the finished
    /// file; what is added reads as the fill value until it is written.
    ///
    /// Only chunked and virtual datasets can grow, so a contiguous one is converted to a
    /// single chunk of its current shape. Data that grows in small steps wants
    /// smaller or larger ones: call [`set_chunking`](Self::set_chunking), and do
    /// it afterwards, because a chunk can only be larger than the dataset where
    /// that can grow.
    ///
    /// ```
    /// use oxih5::FileWriter;
    ///
    /// let mut w = FileWriter::new();
    /// w.write_dataset_i32("log", &[1, 2, 3, 4, 5, 6], &[2, 3])?;
    /// w.set_max_shape("log", &[None, Some(10)])?;
    /// w.set_chunking("log", &[16, 5])?;
    /// # Ok::<(), oxih5::OxiH5Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` if `path` is malformed or names a group, if the
    /// dataset is scalar or compact, or if `max_shape` does not have one entry per dimension, or one that is less
    /// than the current extent or than the chunk's.
    pub fn set_max_shape(
        &mut self,
        path: &str,
        max_shape: &[Option<usize>],
    ) -> Result<(), OxiH5Error> {
        let ds = dataset_mut(&mut self.root, path)?;
        if ds.virtual_mapping().is_none() {
            ensure_filterable(ds, "set_max_shape", path)?;
        }
        let refuse = |what: String| {
            Err(OxiH5Error::Format(format!(
                "set_max_shape('{path}'): {what}"
            )))
        };
        if max_shape.len() != ds.shape.len() {
            return refuse(format!(
                "{} entries for a dataset of {} dimensions",
                max_shape.len(),
                ds.shape.len()
            ));
        }
        for (d, (&max, &extent)) in max_shape.iter().zip(&ds.shape).enumerate() {
            match max {
                Some(max) if max < extent => {
                    return refuse(format!(
                        "dimension {d} has {extent} elements, more than the maximum {max}"
                    ))
                }
                // The largest number means "no limit" in the file.
                Some(max) if max as u64 == u64::MAX => {
                    return refuse(format!(
                        "{max} is no possible maximum; None is for a dimension without a limit"
                    ))
                }
                _ => {}
            }
        }
        if let Storage::Virtual { max_shape: max, .. } = &mut ds.storage {
            *max = MaxShape::Explicit(max_shape.to_vec());
            return Ok(());
        }
        let previous = ds.storage.clone();
        ensure_chunked(ds);
        if let Storage::Chunked { max_shape: max, .. } = &mut ds.storage {
            *max = MaxShape::Explicit(max_shape.to_vec());
        }
        if let Err(err) = chunk_shape_of(ds) {
            ds.storage = previous;
            return Err(err);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Filters that work on elements
    // -----------------------------------------------------------------------

    /// Store a dataset's elements as distances from the smallest one of their
    /// chunk, in as few bits as `mode` asks for (scale-offset, HDF5 filter id
    /// 6).
    ///
    /// Works on datasets of integers or 4- and 8-byte floats, in either byte
    /// order. Elements equal to the dataset's fill value (zero if none is set)
    /// stay exact and do not count for the range. h5py reports the filter as
    /// `dset.scaleoffset`.
    ///
    /// The filter comes before all others, so [`set_deflate`](Self::set_deflate)
    /// compresses its result further. [`set_szip`](Self::set_szip) and
    /// [`set_nbit`](Self::set_nbit) cannot be combined with it.
    ///
    /// **Lossy** for floats, and for integers with [`ScaleOffset::IntegerBits`].
    /// A chunk of floats that has NaN, or a range that does not fit, is stored
    /// whole and stays exact.
    ///
    /// ```
    /// use oxih5::{FileWriter, ScaleOffset};
    ///
    /// let mut w = FileWriter::new();
    /// w.write_dataset_i32("counts", &[1000, 1003, 1001, 1007], &[4])?;
    /// w.set_scaleoffset("counts", ScaleOffset::IntegerAuto)?;
    /// w.write_dataset_f64("metres", &[1.25, 2.5, 3.75], &[3])?;
    /// w.set_scaleoffset("metres", ScaleOffset::DecimalDigits(2))?;
    /// # Ok::<(), oxih5::OxiH5Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` as [`set_shuffle`](Self::set_shuffle), or if `mode`
    /// does not suit the element type (which half floats, booleans, strings and
    /// structured types never do), asks for more bits or digits than the type
    /// has, or if n-bit or szip is set.
    pub fn set_scaleoffset(&mut self, path: &str, mode: ScaleOffset) -> Result<(), OxiH5Error> {
        let ds = dataset_mut(&mut self.root, path)?;
        change_filter(ds, "set_scaleoffset", path, |filter| {
            filter.scaleoffset = Some(mode);
        })
    }

    /// Leave out the bits that a dataset's datatype does not use (n-bit, HDF5
    /// filter id 5).
    ///
    /// This is for integers of reduced precision, which
    /// [`write_dataset_with_precision`](Self::write_dataset_with_precision)
    /// writes. All other types that this writer has use all their bits, also in
    /// compound datatypes with padding between the members: they are stored as
    /// they are, and the filter is recorded but does nothing, as in libhdf5.
    ///
    /// Comes before shuffle and deflate. Lossless.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` as [`set_shuffle`](Self::set_shuffle), or if
    /// scale-offset or szip is set, or for a compound datatype that has too many
    /// members for libhdf5 or that libhdf5 could not read back.
    pub fn set_nbit(&mut self, path: &str) -> Result<(), OxiH5Error> {
        let ds = dataset_mut(&mut self.root, path)?;
        change_filter(ds, "set_nbit", path, |filter| filter.nbit = true)
    }

    /// Compress a dataset's data with szip (HDF5 filter id 4).
    ///
    /// Works on datasets of numbers and booleans, and of arrays of them.
    /// `pixels_per_block` is an even number up to 32, as for `H5Pset_szip`;
    /// larger blocks suit smoother data. Each chunk needs at least that many
    /// elements. Takes the place of [`set_deflate`](Self::set_deflate) and
    /// cannot be combined with it, nor with scale-offset or n-bit.
    ///
    /// A chunk that szip would enlarge is stored without it, which its filter
    /// mask tells readers.
    ///
    /// Many builds of HDF5 have no szip, among them the h5py wheels on PyPI;
    /// they cannot read such a dataset. Deflate can be read everywhere.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::UnsupportedFilter` without the Cargo feature
    /// `szip`, `OxiH5Error::NotFound` if `path` names no dataset, and
    /// `OxiH5Error::Format` as [`set_shuffle`](Self::set_shuffle), or if
    /// `pixels_per_block` is not possible, if the element type or the chunk
    /// shape does not suit the filter, or if one that excludes it is set.
    pub fn set_szip(
        &mut self,
        path: &str,
        coding: SzipCoding,
        pixels_per_block: u32,
    ) -> Result<(), OxiH5Error> {
        if cfg!(not(feature = "szip")) {
            return Err(OxiH5Error::UnsupportedFilter(format!(
                "set_szip('{path}'): szip needs the Cargo feature `szip`"
            )));
        }
        let ds = dataset_mut(&mut self.root, path)?;
        change_filter(ds, "set_szip", path, |filter| {
            filter.szip = Some((coding, pixels_per_block));
        })
    }
}
