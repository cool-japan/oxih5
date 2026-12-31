//! The file on disk: its superblock, and the order of writing.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use oxih5_core::OxiH5Error;
use oxih5_format::checksum::metadata_checksum;
use oxih5_format::edit::FileChanges;
use oxih5_format::{header, superblock};

use crate::{File, FileData};

/// Message types of the superblock extension.
const FILE_SPACE_INFO: u16 = 0x0017;
const CACHE_IMAGE: u16 = 0x0018;

#[derive(Debug)]
pub(super) struct Disk {
    file: std::fs::File,
    source_dir: PathBuf,
    /// Bytes before the superblock. Addresses count from there.
    user_block: u64,
    superblock_version: u8,
    /// End of the allocated part, as an address.
    end: u64,
}

fn u64_at(bytes: &[u8], at: usize) -> Result<u64, OxiH5Error> {
    superblock::read_u64_le(bytes, at)
}

impl Disk {
    pub(super) fn open(path: &Path) -> Result<Self, OxiH5Error> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let mut disk = Self {
            file,
            source_dir: path.parent().unwrap_or(Path::new("")).to_path_buf(),
            user_block: 0,
            superblock_version: 0,
            end: 0,
        };
        let view = disk.view()?;
        let data: &[u8] = &view.data;
        let sb = superblock::parse(data)?;
        sb.require_wide_addresses()?;
        disk.user_block = view.data.user_block_size();
        disk.superblock_version = sb.version;
        // The superblock tells the end as a position in the whole file.
        let end = u64_at(data, disk.end_field())?;
        disk.end = end.checked_sub(disk.user_block).ok_or_else(|| {
            OxiH5Error::Format(format!("the file ends at {end}, before its superblock"))
        })?;
        if disk.end > data.len() as u64 {
            return Err(OxiH5Error::DataTruncated);
        }
        check_bookkeeping(data, &sb)?;
        Ok(disk)
    }

    /// Where the superblock has the end of the file.
    fn end_field(&self) -> usize {
        match self.superblock_version {
            0 => 40,
            1 => 44,
            _ => 28,
        }
    }

    pub(super) fn end(&self) -> u64 {
        self.end
    }

    /// The file in memory of its own, which later changes do not reach.
    pub(super) fn copy(&self) -> Result<File, OxiH5Error> {
        let mut file = &self.file;
        file.seek(SeekFrom::Start(0))?;
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        Ok(File::with_data(FileData::from_vec(data)).with_source_dir(&self.source_dir))
    }

    pub(super) fn view(&self) -> Result<File, OxiH5Error> {
        Ok(File::map(&self.file)?.with_source_dir(&self.source_dir))
    }

    pub(super) fn sync(&self) -> Result<(), OxiH5Error> {
        Ok(self.file.sync_all()?)
    }

    fn write_at(&mut self, address: u64, bytes: &[u8]) -> Result<(), OxiH5Error> {
        self.file.seek(SeekFrom::Start(self.user_block + address))?;
        Ok(self.file.write_all(bytes)?)
    }

    /// Write changes: new blocks, the end of the file, then the rest.
    pub(super) fn write(&mut self, changes: FileChanges) -> Result<(), OxiH5Error> {
        if changes.len > 0 {
            // The gaps between what is written read as zeros.
            let len = self.user_block + changes.end();
            if self.file.metadata()?.len() < len {
                self.file.set_len(len)?;
            }
            for (address, bytes) in &changes.added {
                self.write_at(*address, bytes)?;
            }
            self.write_end(changes.end())?;
        }
        for (address, bytes) in &changes.overwritten {
            self.write_at(*address, bytes)?;
        }
        Ok(())
    }

    fn write_end(&mut self, end: u64) -> Result<(), OxiH5Error> {
        let field = self.end_field();
        let stored = (self.user_block + end).to_le_bytes();
        if self.superblock_version < 2 {
            self.write_at(field as u64, &stored)?;
        } else {
            let mut block = self.view()?.data[..48].to_vec();
            block[field..field + 8].copy_from_slice(&stored);
            let sum = metadata_checksum(&block[..44]).to_le_bytes();
            block[44..].copy_from_slice(&sum);
            self.write_at(0, &block)?;
        }
        self.end = end;
        Ok(())
    }
}

/// Refuse a file that says something about itself that a change would make
/// wrong.
fn check_bookkeeping(data: &[u8], sb: &superblock::Superblock) -> Result<(), OxiH5Error> {
    let refuse = |what: &str| {
        Err(OxiH5Error::NotImplemented(format!(
            "changing a file {what}"
        )))
    };
    if sb.version >= 2 && data[11] & 0x05 != 0 {
        return refuse(
            "that is marked as open for writing; `h5clear -s` removes the mark if no program has it open",
        );
    }
    let Some(extension) = sb.superblock_extension_address else {
        return Ok(());
    };
    for message in header::parse_messages(data, extension)? {
        match message.msg_type {
            CACHE_IMAGE => return refuse("with a metadata cache image"),
            // Version, strategy, and in version 1 whether free space is recorded.
            // Strategy 1 is "all, recorded" in version 0, and "pages" in
            // version 1, where metadata and values must not share a page.
            FILE_SPACE_INFO => match message.data[..] {
                [0, 1, ..] => return refuse("that records its free space"),
                [1, _, persist, ..] if persist != 0 => {
                    return refuse("that records its free space")
                }
                [1, 1, ..] => {
                    return refuse(
                        "that allocates space in pages; `h5repack -S FSM_AGGR` changes that",
                    )
                }
                _ => {}
            },
            _ => {}
        }
    }
    Ok(())
}
