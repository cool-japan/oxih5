//! Changing existing files.

mod add;
mod dataset;
mod disk;

use std::collections::HashMap;
use std::path::Path;

use oxih5_core::OxiH5Error;
use oxih5_format::edit::Changes;
use oxih5_format::superblock;

use crate::{File, FileData};
use dataset::KnownChunks;
use disk::Disk;

/// Changes an existing HDF5 file in place: extends and overwrites datasets, and
/// adds objects, links and attributes.
///
/// Everything in the file that a call does not name stays as it is, including
/// what this library cannot read. New data goes to the end of the file, and the
/// space of what it replaces is not used again; `h5repack` gives it back.
///
/// Every method checks first and writes then: when it returns an error other
/// than [`OxiH5Error::Io`], the file is unchanged.
///
/// # Interruptions
///
/// A method writes new blocks first, which nothing refers to yet, then the new
/// end of the file, and at last the places that refer to the new blocks. A
/// program that is killed before that leaves the file as it was, though longer.
/// Only the last step, usually a few hundred bytes, must not be interrupted.
/// The operating system may reorder what it writes until [`FileEditor::sync`]
/// returns, which matters when the machine itself stops. Data that is
/// overwritten without a filter is written over the old data directly.
///
/// # Other programs
///
/// The file is not locked. Nobody else may change it or map it into memory in
/// the meantime.
///
/// # Example
///
/// ```
/// use oxih5::{FileEditor, FileWriter};
///
/// let path = std::env::temp_dir().join("oxih5_doctest_edit.h5");
/// let mut writer = FileWriter::new();
/// writer.create_dataset_unlimited(
///     "log",
///     &[3],
///     &[2],
///     &oxih5::Dtype::Int { size: 4, signed: true, order: oxih5::ByteOrder::Little },
///     &[1i32, 2, 3].map(i32::to_le_bytes).concat(),
/// )?;
/// writer.build(&path)?;
///
/// let mut editor = FileEditor::open(&path)?;
/// editor.append("log", &[4i32, 5].map(i32::to_le_bytes).concat())?;
/// editor.sync()?;
/// assert_eq!(oxih5::open(&path)?.dataset("log")?.as_i32()?, [1, 2, 3, 4, 5]);
/// # std::fs::remove_file(&path)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct FileEditor {
    disk: Disk,
    /// Stored chunks of the datasets changed so far, by header address.
    known: HashMap<u64, KnownChunks>,
}

impl FileEditor {
    /// Open a file for changes.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Io`] when the file cannot be opened for reading and
    /// writing, and [`OxiH5Error::NotImplemented`] for one whose bookkeeping
    /// would become wrong: with free space that is recorded in the file,
    /// allocation in pages, a metadata cache image, or a mark that another program has it open.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OxiH5Error> {
        let disk = Disk::open(path.as_ref())?;
        Ok(Self {
            disk,
            known: HashMap::new(),
        })
    }

    /// The file as it is now, read into memory. Later changes do not show up in
    /// the handle.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Io`] when the file cannot be read.
    pub fn read(&self) -> Result<File, OxiH5Error> {
        self.disk.copy()
    }

    /// Wait until everything has reached the disk.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Io`] when that fails.
    pub fn sync(&self) -> Result<(), OxiH5Error> {
        self.disk.sync()
    }

    /// Work out changes on a view of the file, then write them.
    fn change<T>(
        &mut self,
        work: impl FnOnce(&File, &mut Changes<'_>) -> Result<T, OxiH5Error>,
    ) -> Result<T, OxiH5Error> {
        let view = self.disk.view()?;
        let data: &FileData = &view.data;
        let mut changes = Changes::new(data, self.disk.end());
        let result = work(&view, &mut changes)?;
        let changes = changes.finish()?;
        drop(view);
        self.disk.write(changes)?;
        Ok(result)
    }
}

/// Half of how many entries the nodes of the file's version 1 trees have room
/// for.
#[derive(Clone, Copy)]
struct TreeK {
    /// Symbol table nodes of groups.
    group_leaf: u16,
    /// B-tree nodes of groups.
    group_internal: u16,
    /// B-tree nodes of chunks.
    chunk: u16,
}

impl TreeK {
    /// The superblock's numbers, or the defaults of the format where it has
    /// none.
    fn read(data: &[u8]) -> Result<Self, OxiH5Error> {
        let version = superblock::parse(data)?.version;
        let field = |at| superblock::read_u16_le(data, at);
        let stored = match version {
            0 => [field(16)?, field(18)?, 0],
            1 => [field(16)?, field(18)?, field(24)?],
            _ => superblock::read_superblock_extension(data)?
                .and_then(|e| e.btree_k)
                .map_or([0; 3], |k| {
                    [
                        k.group_leaf_k,
                        k.group_internal_k,
                        k.indexed_storage_internal_k,
                    ]
                }),
        };
        let or = |k: u16, default| if k == 0 { default } else { k };
        Ok(Self {
            group_leaf: or(stored[0], 4),
            group_internal: or(stored[1], 16),
            chunk: or(stored[2], 32),
        })
    }
}
