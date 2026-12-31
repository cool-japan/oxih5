//! `File` — an open HDF5 file handle.
//!
//! Extracted from `lib.rs` to keep individual source files under the 2000-line
//! limit.  Resolves dataset and group paths, exposes superblock metadata, and
//! dereferences HDF5 object references.

use oxih5_core::{Attribute, Dataset, OxiH5Error};
use oxih5_format::superblock::SuperblockExtension;
use oxih5_format::{superblock, ChunkIndexCache};

use crate::links::GroupRef;
use crate::reader::read_attributes;
use crate::virtual_dataset::Memo;
use crate::{
    AttrView, ChunkLocation, DatasetInfo, DimSelection, FileData, FileInfo, Group, Hyperslab,
    ObjectKind,
};

/// An open HDF5 file (file bytes held in memory or memory-mapped).
///
/// A clone shares the bytes with the original.
#[derive(Clone)]
pub struct File {
    pub(crate) data: FileData,
    /// Directory of the source file, used to resolve relative external link paths.
    pub(crate) source_dir: std::path::PathBuf,
    /// Pre-parsed chunk index cache shared across all reads from this file.
    pub(crate) chunk_cache: ChunkIndexCache,
    /// How many virtual datasets led to this file.
    pub(crate) nesting: u8,
    /// Where this file is, when another file led to it.
    pub(crate) origin: Option<std::sync::Arc<std::path::PathBuf>>,
    pub(crate) external_data: ExternalData,
}

/// Which files without HDF5 structure a dataset may take its values from.
///
/// The names are in the file, and any file that can be read would do, so one
/// from an untrusted source could have a program hand out its host's files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExternalData {
    /// None, because the directory of the HDF5 file is not known.
    Nowhere,
    /// Those in the directory of the HDF5 file or below it.
    Beside,
    /// All.
    Anywhere,
}

/// Tells files apart that one read has open. The same file can be open more
/// than once, at different places in memory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum FileId {
    Path(std::sync::Arc<std::path::PathBuf>),
    Memory(*const u8),
}

impl File {
    /// Open an HDF5 file for reading, loading all bytes into a heap `Vec<u8>`.
    ///
    /// For large files consider [`File::open_mmap`] which uses memory-mapped
    /// I/O instead and pages in only the regions that are actually touched.
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> Result<Self, OxiH5Error> {
        crate::open(path)
    }

    /// Open an HDF5 file for reading using memory-mapped I/O.
    ///
    /// The OS pages in only the regions that are actually touched, which makes
    /// opening large (100 MB+) HDF5 files essentially free.  The file must
    /// not be modified externally for the lifetime of this handle.
    pub fn open_mmap<P: AsRef<std::path::Path>>(path: P) -> Result<Self, OxiH5Error> {
        crate::open_mmap(path)
    }

    /// Open an HDF5 file from in-memory bytes (for testing and fuzzing).
    ///
    /// The provided bytes are copied into a heap-allocated `Arc<Vec<u8>>` and
    /// parsed exactly as if the file had been loaded via [`File::open`].  This
    /// is useful in unit tests and fuzzing harnesses where no filesystem path
    /// is available.
    pub fn open_from_bytes(data: &[u8]) -> Result<Self, OxiH5Error> {
        Ok(Self::with_data(FileData::from_vec(data.to_vec())))
    }

    pub(crate) fn with_data(data: FileData) -> Self {
        File {
            data,
            source_dir: std::path::PathBuf::from("."),
            chunk_cache: ChunkIndexCache::new(),
            nesting: 0,
            origin: None,
            external_data: ExternalData::Nowhere,
        }
    }

    pub(crate) fn id(&self) -> FileId {
        match &self.origin {
            Some(path) => FileId::Path(path.clone()),
            None => FileId::Memory(self.data.as_ptr()),
        }
    }

    /// Map a file that is already open into memory.
    ///
    /// The mapping stays valid when `file` is closed.  The file must not be
    /// modified for the lifetime of this handle.  Other files that this one
    /// refers to are looked for in the current directory unless
    /// [`File::with_source_dir`] names another; external data without HDF5
    /// structure is only read when it does.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Io`] when the file cannot be mapped.
    #[allow(unsafe_code)]
    pub fn map(file: &std::fs::File) -> Result<Self, OxiH5Error> {
        // SAFETY: the mapping is read-only and nothing in this library writes
        // to it. The caller must not change the file while it exists.
        let map = unsafe { memmap2::Mmap::map(file) }.map_err(OxiH5Error::Io)?;
        Ok(Self::with_data(FileData::from_map(map)))
    }

    /// Set the directory in which files that this one refers to are looked for,
    /// for external links, external data and virtual datasets.
    #[must_use]
    pub fn with_source_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.source_dir = dir.into();
        if self.external_data == ExternalData::Nowhere {
            self.external_data = ExternalData::Beside;
        }
        self
    }

    /// Allow datasets whose values are in external files without HDF5 structure
    /// to name any file.
    ///
    /// By default such a file must be in the directory of the HDF5 file, or the
    /// one given to [`File::with_source_dir`], or below it, also after symbolic
    /// links are resolved. The file names come from the HDF5 file, so only use
    /// this when its origin is trusted: it could name any file that the program
    /// can read. Names are also looked for in the current directory then, as
    /// libhdf5 does. Files reached through external links and virtual datasets
    /// inherit the setting.
    ///
    /// External links and virtual datasets themselves are not limited by it:
    /// they may name any file, but only HDF5 files can be read through them.
    #[must_use]
    pub fn with_external_data_anywhere(mut self) -> Self {
        self.external_data = ExternalData::Anywhere;
        self
    }

    /// Limit the buffers a read may allocate to `max` bytes each; `None`, the
    /// default, sets no limit.
    ///
    /// A dataset's dimensions are plain numbers in its header, so a damaged or
    /// hostile file of a few kilobytes can declare terabytes.  Set a limit when
    /// reading files from an untrusted source: a dataset, slice or chunk that
    /// needs a larger buffer is then an error before anything is allocated.
    /// Without a limit, a size that overflows or that the system refuses is
    /// still an error.
    ///
    /// The limit covers chunked and virtual datasets; contiguous and compact
    /// ones cannot exceed the file itself.  It does not cover what a compressed
    /// chunk expands to, which DEFLATE bounds at about 1030 times the chunk's
    /// stored size.  It applies to groups obtained from this handle and to
    /// files reached through its external links and virtual datasets.
    ///
    /// ```no_run
    /// let file = oxih5::File::open("untrusted.h5")?.with_max_read_bytes(Some(1 << 30));
    /// # Ok::<(), oxih5::OxiH5Error>(())
    /// ```
    #[must_use]
    pub fn with_max_read_bytes(mut self, max: Option<usize>) -> Self {
        self.chunk_cache = self.chunk_cache.with_max_read_bytes(max);
        self
    }

    /// List all top-level dataset names in the root group.
    ///
    /// Note: this only lists datasets at the root level, not those inside nested groups,
    /// and not those in other files that an external link leads to.
    pub fn dataset_names(&self) -> Result<Vec<String>, OxiH5Error> {
        self.root()?.datasets()
    }

    /// Read a dataset by path.
    ///
    /// Supports both flat names (`"temperature"`) and hierarchical paths
    /// (`"/group1/subgroup/data"` or `"group1/subgroup/data"`).
    pub fn dataset(&self, path: &str) -> Result<Dataset, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        info.into_dataset(&file)
    }

    /// Shape, datatype and storage of the dataset at `path`, without reading its
    /// values.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotFound`] when there is no dataset at `path`, and
    /// [`OxiH5Error::Format`] when its object header is damaged.
    pub fn dataset_info(&self, path: &str) -> Result<DatasetInfo, OxiH5Error> {
        Ok(self.locate_dataset(path)?.1)
    }

    /// Where the chunks of the dataset at `path` are stored.
    ///
    /// Chunks that were never written are left out.  The addresses count from
    /// the start of the file that has the dataset, which is another one when
    /// `path` goes through an external link.
    ///
    /// # Errors
    ///
    /// Those of [`File::dataset_info`], and [`OxiH5Error::Format`] when the
    /// dataset is not chunked or its chunk index is damaged.
    pub fn chunk_locations(&self, path: &str) -> Result<Vec<ChunkLocation>, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        info.chunk_locations(&file)
    }

    /// The file that has the dataset at `path`, and the dataset.
    fn locate_dataset(&self, path: &str) -> Result<(File, DatasetInfo), OxiH5Error> {
        if path.split('/').all(str::is_empty) {
            return Err(OxiH5Error::NotFound(path.to_string()));
        }
        self.locate_dataset_from(GroupRef::root(&self.data)?, path)
    }

    /// Like [`File::locate_dataset`], for a path that starts at `base`.
    pub(crate) fn locate_dataset_from(
        &self,
        base: GroupRef,
        path: &str,
    ) -> Result<(File, DatasetInfo), OxiH5Error> {
        let (file, header) = self.locate(base, path)?;
        let info = DatasetInfo::read(&file, header, path)?;
        Ok((file, info))
    }

    /// Get the root group handle.
    pub fn root(&self) -> Result<Group, OxiH5Error> {
        Ok(self.group_handle(GroupRef::root(&self.data)?, "/"))
    }

    pub(crate) fn group_handle(&self, group: GroupRef, name: &str) -> Group {
        let (btree_address, heap_address) = group.symbol_table.unwrap_or((0, 0));
        Group {
            name: name.to_string(),
            object_header_address: group.header,
            btree_address,
            heap_address,
            new_style: group.symbol_table.is_none(),
            file: self.clone(),
        }
    }

    /// Navigate to a group by hierarchical path (e.g. `"/sensors/imu"` or `"sensors/imu"`).
    ///
    /// Pass `"/"` or `""` to get the root group.
    pub fn group(&self, path: &str) -> Result<Group, OxiH5Error> {
        let Some(name) = path.split('/').rfind(|s| !s.is_empty()) else {
            return self.root();
        };
        self.group_from(GroupRef::root(&self.data)?, path, name)
    }

    /// The group at `path`, which starts at `base`, as a handle called `name`.
    pub(crate) fn group_from(
        &self,
        base: GroupRef,
        path: &str,
        name: &str,
    ) -> Result<Group, OxiH5Error> {
        let (file, header) = self.locate(base, path)?;
        let group = GroupRef::at(&file.data, header).map_err(|e| match e {
            OxiH5Error::NotFound(_) => OxiH5Error::NotFound(format!("'{path}' is not a group")),
            other => other,
        })?;
        Ok(file.group_handle(group, name))
    }

    /// Read a sub-region of a dataset using lazy (per-chunk) loading.
    ///
    /// `ranges` specifies one `Range<usize>` per dimension.  For a 1-D dataset of
    /// length 100, `ranges = [10..20]` returns elements 10–19.
    ///
    /// For chunked datasets only the chunks overlapping `ranges` are decompressed.
    /// For contiguous/compact datasets the full data is loaded first.
    pub fn dataset_slice(
        &self,
        path: &str,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<Dataset, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        info.into_slice(&file, ranges)
    }

    /// Read a sub-region of a dataset using a strided HDF5 hyperslab selection.
    ///
    /// Each [`DimSelection`] specifies `start`/`stride`/`count`/`block` for one
    /// dimension.  For chunked datasets only the chunks overlapping the selection
    /// bounding box are decompressed — interior elements not passing the stride/block
    /// filter are dropped without reading.  For contiguous/compact datasets the full
    /// data is loaded and then sampled.
    pub fn dataset_hyperslab(
        &self,
        path: &str,
        selection: &[DimSelection],
    ) -> Result<Dataset, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        let dims = selection.to_vec();
        info.into_hyperslab(&file, &Hyperslab { dims })
    }

    /// Check whether the given path (dataset or group) exists in the file.
    ///
    /// Accepts both bare names (`"temperature"`) and hierarchical paths
    /// (`"/group1/data"`).  Returns `false` for paths that cannot be navigated.
    pub fn contains(&self, path: &str) -> bool {
        self.dataset_info(path).is_ok() || self.group(path).is_ok()
    }

    /// Walk the entire file tree in pre-order, calling `visitor` for every
    /// dataset and group encountered.
    ///
    /// The visitor receives `(full_path: &str, is_group: bool)`.
    /// Groups are visited before their children.  Non-fatal errors while
    /// descending into sub-groups are silently skipped, and so are external
    /// links, which lead to other files.
    pub fn walk(&self, visitor: &mut impl FnMut(&str, bool)) -> Result<(), OxiH5Error> {
        let root = self.root()?;
        self.walk_group(&root, "/", &mut Vec::new(), visitor)
    }

    fn walk_group(
        &self,
        group: &Group,
        path: &str,
        above: &mut Vec<u64>,
        visitor: &mut impl FnMut(&str, bool),
    ) -> Result<(), OxiH5Error> {
        // Visit datasets in this group.
        if let Ok(datasets) = group.datasets() {
            for ds_name in &datasets {
                let full_path = if path == "/" {
                    format!("/{ds_name}")
                } else {
                    format!("{path}/{ds_name}")
                };
                visitor(&full_path, false);
            }
        }

        // Visit sub-groups, then recurse into each.
        if let Ok(group_names) = group.groups() {
            for grp_name in &group_names {
                let full_path = if path == "/" {
                    format!("/{grp_name}")
                } else {
                    format!("{path}/{grp_name}")
                };
                visitor(&full_path, true);
                if let Ok(sub_group) = self.group(&full_path) {
                    // A link can lead back to a group that contains it.
                    if above.contains(&sub_group.object_header_address)
                        || sub_group.object_header_address == group.object_header_address
                    {
                        continue;
                    }
                    above.push(group.object_header_address);
                    // Errors from deeper levels are swallowed; the walk continues.
                    let _ = self.walk_group(&sub_group, &full_path, above, visitor);
                    above.pop();
                }
            }
        }

        Ok(())
    }

    /// Return file-level metadata from the superblock.
    pub fn info(&self) -> Result<FileInfo, OxiH5Error> {
        let sb = superblock::parse(&self.data)?;
        Ok(FileInfo {
            superblock_version: sb.version,
            file_size: self.data.user_block_size() + self.data.len() as u64,
            offset_size: sb.size_of_offsets,
            length_size: sb.size_of_lengths,
            superblock_extension_address: sb.superblock_extension_address,
        })
    }

    /// Parse and return the interpretable messages from this file's superblock
    /// extension, or `Ok(None)` when the file has no extension.
    ///
    /// The superblock extension is a regular object header carrying file-level
    /// metadata messages.  It exists only for superblock versions 2 and 3
    /// (versions 0/1 carry a Driver Info Block instead) and only when the
    /// superblock's extension-address field is defined.  This accessor decodes
    /// the messages oxih5 currently understands — B-tree 'K' Values (0x0013),
    /// Shared Message Table (0x000F), File Space Info (0x0017) and Driver Info
    /// (0x0014) — and surfaces them via [`SuperblockExtension`].
    ///
    /// A malformed message (too short to decode, or an unsupported message
    /// version) is reported as a typed error rather than silently ignored.
    ///
    /// Note: the returned [`crate::BtreeKValues`] are surfaced for inspection only.
    /// oxih5's old-style B-tree/group traversal currently uses the HDF5
    /// specification default K values, which is correct for all standard files.
    /// Applying non-default K values from the extension to traversal is a
    /// documented follow-up (it would require threading the values into the
    /// B-tree and group readers).
    pub fn superblock_extension(&self) -> Result<Option<SuperblockExtension>, OxiH5Error> {
        superblock::read_superblock_extension(&self.data)
    }

    /// Resolve an HDF5 object reference (absolute byte address) to a `Dataset` or `Group`.
    ///
    /// `addr` is the absolute byte offset of the target object's header, as returned
    /// by `AttrView::as_object_refs()` or `values::decode_object_refs()`.
    /// Returns `OxiH5Error::NotFound` for `u64::MAX` (undefined reference).
    pub fn object_at(&self, addr: u64) -> Result<ObjectKind, OxiH5Error> {
        if addr == u64::MAX {
            return Err(OxiH5Error::NotFound("undefined object reference".into()));
        }
        let name = format!("@{addr:#x}");
        match GroupRef::at(&self.data, addr) {
            Ok(group) => Ok(ObjectKind::Group(self.group_handle(group, &name))),
            Err(OxiH5Error::NotFound(_)) => DatasetInfo::read(self, addr, &name)?
                .into_dataset(self)
                .map(ObjectKind::Dataset),
            Err(e) => Err(e),
        }
    }

    /// Resolve an object reference directly to a `Dataset`.
    ///
    /// Convenience wrapper around `object_at` that returns `TypeMismatch` if the
    /// referenced object is a group rather than a dataset.
    pub fn dataset_at(&self, addr: u64) -> Result<Dataset, OxiH5Error> {
        match self.object_at(addr)? {
            ObjectKind::Dataset(ds) => Ok(ds),
            ObjectKind::Group(_) => Err(OxiH5Error::TypeMismatch),
        }
    }

    /// Return `AttrView` wrappers for all attributes on a dataset at `path`.
    ///
    /// Each `AttrView` owns its `Attribute` data and borrows the file bytes
    /// from `self` for the duration of the returned views' lifetime.
    pub fn attr_views(&self, path: &str) -> Result<Vec<AttrView<'_>>, OxiH5Error> {
        let header_addr = self.resolve_dataset_header_addr(path)?;
        let attrs = read_attributes(&self.data, header_addr)?;
        Ok(attrs
            .into_iter()
            .map(|a| AttrView::new(a, &self.data))
            .collect())
    }

    /// Read only the attributes from the object header at `addr`.
    ///
    /// Does NOT read dataspace, layout, or data — lightweight for metadata-only
    /// access.  Intended for use by callers (e.g. `oxinetcdf`) that already
    /// know the header address from an object reference or prior navigation and
    /// need only attribute metadata without the cost of loading dataset data.
    ///
    /// Returns `OxiH5Error::NotFound` for `u64::MAX` (undefined reference).
    pub fn attrs_of(&self, addr: u64) -> Result<Vec<Attribute>, OxiH5Error> {
        if addr == u64::MAX {
            return Err(OxiH5Error::NotFound("undefined object reference".into()));
        }
        read_attributes(&self.data, addr)
    }

    /// Returns the object-header address of the dataset or group at `path`.
    ///
    /// This is the raw HDF5 file byte-offset of the object header, providing a
    /// stable, cross-group identifier for an object.  Useful as a map key in
    /// dimension-scale resolution (e.g. `oxinetcdf`'s DIMENSION_LIST address map).
    ///
    /// Returns [`OxiH5Error::NotFound`] if `path` does not exist.
    pub fn header_addr_of(&self, path: &str) -> Result<u64, OxiH5Error> {
        if path.starts_with('/') && path.split('/').all(str::is_empty) {
            return Ok(GroupRef::root(&self.data)?.header);
        }
        self.resolve_dataset_header_addr(path)
    }

    /// Internal helper: resolve the object header address for the dataset at `path`.
    pub(crate) fn resolve_dataset_header_addr(&self, path: &str) -> Result<u64, OxiH5Error> {
        if path.split('/').all(str::is_empty) {
            return Err(OxiH5Error::NotFound(path.to_string()));
        }
        self.locate_here(GroupRef::root(&self.data)?, path)
    }

    /// Read a dataset of any datatype, as one [`oxih5_format::values::Value`]
    /// per element, in row-major order.
    ///
    /// This takes more memory and time than [`File::dataset`], whose bytes need
    /// no decoding for plain numbers.
    ///
    /// # Errors
    ///
    /// Those of [`File::dataset`], and [`OxiH5Error::Format`] when the bytes do
    /// not fit the datatype.
    pub fn dataset_values(
        &self,
        path: &str,
    ) -> Result<Vec<oxih5_format::values::Value>, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        info.into_values(&file, &Memo::default())
    }

    /// Decode a vlen-string dataset as `Vec<String>`.
    ///
    /// A convenience shortcut for the common pattern of reading a vlen-string
    /// dataset and decoding all elements to UTF-8 `String`s.
    ///
    /// Returns `OxiH5Error::TypeMismatch` if the dataset dtype is not a vlen string.
    pub fn dataset_strings(&self, path: &str) -> Result<Vec<String>, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        info.into_strings(&file)
    }

    /// Decode a variable-length sequence dataset (datatype class 9 `VarLen`)
    /// into one [`oxih5_format::values::Value::Sequence`] per element.
    ///
    /// Works for both contiguous and chunked layouts: the chunked read path
    /// assembles the on-disk 16-byte global-heap references, which are then
    /// dereferenced here.  Returns [`OxiH5Error::TypeMismatch`] if the dataset
    /// is not a vlen sequence (vlen *strings* should use [`File::dataset_strings`]).
    pub fn dataset_vlen_sequences(
        &self,
        path: &str,
    ) -> Result<Vec<oxih5_format::values::Value>, OxiH5Error> {
        let (file, info) = self.locate_dataset(path)?;
        info.into_sequences(&file)
    }
}

impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let size = self.data.len();
        let root_datasets = self.dataset_names().map(|v| v.len()).unwrap_or(0);
        write!(
            f,
            "File {{ size: {} bytes, root_datasets: {} }}",
            size, root_datasets
        )
    }
}
