//! Reading virtual datasets, whose elements are in other datasets.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use oxih5_core::{Dtype, OxiH5Error};
use oxih5_format::vds::{
    parse_vds_mapping, selection_runs, unlimited_extent, unlimited_len, VdsSelection, UNLIMITED,
};
use oxih5_format::{limits, DimSelection, Hyperslab};

use crate::file::FileId;
use crate::links::{resolve_external_path, GroupRef};
use crate::{DatasetInfo, File};

/// Virtual datasets inside one another that are followed. A dataset that is its
/// own source would otherwise never end.
const MAX_NESTING: u8 = 16;

/// What has been read of the virtual datasets that are sources of the one being
/// read. Without it, a small file in which each is a source of the next one
/// several times over would take exponential time.
#[derive(Default)]
pub(crate) struct Memo {
    infos: RefCell<HashMap<(FileId, u64), Rc<DatasetInfo>>>,
    values: RefCell<HashMap<(FileId, u64), Rc<dyn Any>>>,
    /// The sources that are being read, each for the one before it.
    pending: RefCell<Vec<(FileId, u64)>>,
}

impl Memo {
    fn info(&self, file: &File, header: u64) -> Result<Rc<DatasetInfo>, OxiH5Error> {
        let id = (file.id(), header);
        if let Some(info) = self.infos.borrow().get(&id) {
            return Ok(info.clone());
        }
        let info = Rc::new(DatasetInfo::read_with(file, header, "source", self)?);
        if info.sources.is_some() {
            self.infos.borrow_mut().insert(id, info.clone());
        }
        Ok(info)
    }

    /// The values of a source, which `read` gets if they are not here. All
    /// calls on one memo ask for the same `T`.
    fn values<T: Clone + 'static>(
        &self,
        file: &File,
        header: u64,
        read: impl FnOnce(&DatasetInfo) -> Result<Vec<T>, OxiH5Error>,
    ) -> Result<(Rc<DatasetInfo>, Vec<T>), OxiH5Error> {
        let id = (file.id(), header);
        let known = self.values.borrow().get(&id).cloned();
        let info = self.info(file, header)?;
        if let Some(values) = known.and_then(|v| v.downcast::<Vec<T>>().ok()) {
            return Ok((info, values.to_vec()));
        }
        if self.pending.borrow().contains(&id) {
            return Err(OxiH5Error::Format(
                "a virtual dataset that is a source of itself".into(),
            ));
        }
        if self.pending.borrow().len() >= usize::from(MAX_NESTING) {
            return Err(too_deep());
        }
        self.pending.borrow_mut().push(id.clone());
        let values = read(&info);
        self.pending.borrow_mut().pop();
        let values = values?;
        if info.sources.is_some() {
            self.values.borrow_mut().insert(id, Rc::new(values.clone()));
        }
        Ok((info, values))
    }
}

/// The sources of a virtual dataset and its size.
#[derive(Debug, Clone)]
pub(crate) struct VirtualLayout {
    /// The current extent. It depends on the sources when the dataset has no
    /// limit.
    pub(crate) dims: Vec<u64>,
    parts: Vec<Part>,
}

/// One region of a virtual dataset and where its elements are.
#[derive(Debug, Clone)]
struct Part {
    file: File,
    header: u64,
    source: VdsSelection,
    target: VdsSelection,
}

fn too_deep() -> OxiH5Error {
    OxiH5Error::Format(format!(
        "more than {MAX_NESTING} virtual datasets inside one another"
    ))
}

/// No value for an error that says that something does not exist.
fn missing<T>(e: OxiH5Error) -> Result<Option<T>, OxiH5Error> {
    match e {
        OxiH5Error::NotFound(_) => Ok(None),
        OxiH5Error::Io(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        other => Err(other),
    }
}

/// The sources that have been opened; `None` for a file that does not exist.
struct Sources<'a> {
    file: &'a File,
    opened: HashMap<String, Option<File>>,
}

impl Sources<'_> {
    /// Find a source dataset. Like libhdf5, treat one that does not exist as a
    /// region without values.
    fn find(&mut self, name: &str, path: &str) -> Result<Option<(File, u64)>, OxiH5Error> {
        let file = if name.is_empty() || name == "." {
            self.file.clone()
        } else if let Some(file) = self.opened.get(name) {
            match file {
                Some(file) => file.clone(),
                None => return Ok(None),
            }
        } else {
            let resolved = resolve_external_path(name, &self.file.source_dir);
            let file = self
                .file
                .open_beside(&resolved)
                .map(Some)
                .or_else(missing)?;
            self.opened.insert(name.to_string(), file.clone());
            match file {
                Some(file) => file,
                None => return Ok(None),
            }
        };
        let file = File {
            nesting: self.file.nesting + 1,
            ..file
        };
        let root = GroupRef::root(&file.data)?;
        file.locate(root, path).map(Some).or_else(missing)
    }
}

/// A source's name with the number of the block in place of `%b`, and whether
/// there was one. `%%` stands for a percent sign.
fn numbered(name: &str, block: u64) -> (String, bool) {
    let mut out = String::new();
    let mut found = false;
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('%', Some('%')) => {
                chars.next();
                out.push('%');
            }
            ('%', Some('b')) => {
                chars.next();
                found = true;
                out.push_str(&block.to_string());
            }
            _ => out.push(c),
        }
    }
    (out, found)
}

impl VirtualLayout {
    /// Find the sources of a dataset whose mapping is in the global heap.
    pub(crate) fn read(
        file: &File,
        heap_address: u64,
        heap_index: u32,
        stored_dims: &[u64],
        memo: &Memo,
    ) -> Result<Self, OxiH5Error> {
        if file.nesting >= MAX_NESTING {
            return Err(too_deep());
        }
        // Without any region there is no mapping either.
        if heap_address == u64::MAX {
            return Ok(VirtualLayout {
                dims: stored_dims.to_vec(),
                parts: Vec::new(),
            });
        }
        let mapping = parse_vds_mapping(&file.data, heap_address, heap_index, 8)?;
        let mut sources = Sources {
            file,
            opened: HashMap::new(),
        };
        let mut parts = Vec::new();
        // The least size that the limited regions need, and the size that the
        // others have now.
        let mut least = vec![0; stored_dims.len()];
        let mut grown: Vec<Option<u64>> = vec![None; stored_dims.len()];

        for entry in mapping.entries {
            let (file_name, many_files) = numbered(&entry.source_file, 0);
            let (path, many_paths) = numbered(&entry.source_dataset, 0);
            let Some((at, unlimited)) = entry.virtual_selection.unlimited() else {
                for (l, end) in least
                    .iter_mut()
                    .zip(entry.virtual_selection.bounds().unwrap_or_default())
                {
                    *l = end.max(*l);
                }
                if let Some((file, header)) = sources.find(&file_name, &path)? {
                    parts.push(Part {
                        file,
                        header,
                        source: entry.source_selection,
                        target: entry.virtual_selection,
                    });
                }
                continue;
            };
            let grown = grown.get_mut(at).ok_or_else(|| {
                OxiH5Error::Format("virtual dataset: a selection of a higher rank".into())
            })?;
            let mut grow = |to: u64| *grown = Some(grown.unwrap_or(0).max(to));
            grow(0);

            if let Some((source_at, source_unlimited)) = entry.source_selection.unlimited() {
                // As much as the source has now.
                let Some((file, header)) = sources.find(&file_name, &path)? else {
                    continue;
                };
                let info = memo.info(&file, header)?;
                let size = info.dims().get(source_at).copied().unwrap_or(0);
                let extent = unlimited_extent(unlimited, unlimited_len(source_unlimited, size));
                grow(extent);
                parts.push(Part {
                    file,
                    header,
                    source: entry.source_selection.clipped(size),
                    target: entry.virtual_selection.clipped(extent),
                });
                continue;
            }

            // One source per block, up to the first that does not exist.
            let VdsSelection::Hyperslab(slab) = &entry.virtual_selection else {
                continue;
            };
            if !(many_files || many_paths) || unlimited.block == UNLIMITED {
                return Err(OxiH5Error::Format(
                    "virtual dataset: an unlimited region with a limited source".into(),
                ));
            }
            for block in 0.. {
                let (file_name, _) = numbered(&entry.source_file, block);
                let (path, _) = numbered(&entry.source_dataset, block);
                let Some((file, header)) = sources.find(&file_name, &path)? else {
                    break;
                };
                let start = block
                    .checked_mul(unlimited.stride)
                    .and_then(|n| n.checked_add(unlimited.start))
                    .ok_or_else(|| OxiH5Error::Format("virtual dataset: too many blocks".into()))?;
                grow(start.saturating_add(unlimited.block));
                let mut dims = slab.dims.clone();
                dims[at] = DimSelection {
                    start,
                    stride: 1,
                    count: 1,
                    block: unlimited.block,
                };
                parts.push(Part {
                    file,
                    header,
                    source: entry.source_selection.clone(),
                    target: VdsSelection::Hyperslab(Hyperslab { dims }),
                });
            }
        }

        let dims = stored_dims
            .iter()
            .zip(least)
            .zip(grown)
            .map(|((&stored, least), grown)| grown.map_or(stored, |g| g.max(least)))
            .collect();
        Ok(VirtualLayout { dims, parts })
    }

    /// Read all elements as bytes of type `dtype`.
    pub(crate) fn read_bytes(
        &self,
        dtype: &Dtype,
        elem_size: usize,
        fill: Option<&[u8]>,
        max_read_bytes: Option<usize>,
        memo: &Memo,
    ) -> Result<Vec<u8>, OxiH5Error> {
        if dtype.contains_vlen() {
            return Err(OxiH5Error::NotImplemented(
                "the bytes of a virtual dataset with variable-length elements, which are \
                 references into its source files; dataset_strings and dataset_vlen_sequences \
                 read the values"
                    .into(),
            ));
        }
        let len = limits::byte_len(&self.dims, elem_size)?;
        let mut out = limits::alloc_filled(len, fill, max_read_bytes)?;
        self.gather(&mut out, elem_size, |file, header| {
            let (info, data) = memo.values(file, header, |i| i.read_elements(file, memo))?;
            Ok((
                info.dims().to_vec(),
                crate::convert::convert(data, info.dtype(), dtype)?,
            ))
        })?;
        Ok(out)
    }

    /// Read all elements as values that `read` gets from a source. Regions
    /// without a source get the default value.
    pub(crate) fn read_values<T: Clone + Default + 'static>(
        &self,
        max_read_bytes: Option<usize>,
        memo: &Memo,
        read: impl Fn(&DatasetInfo, &File) -> Result<Vec<T>, OxiH5Error>,
    ) -> Result<Vec<T>, OxiH5Error> {
        let len = limits::byte_len(&self.dims, 1)?;
        let bytes = len.saturating_mul(std::mem::size_of::<T>());
        // Only to find out whether so much can be had.
        drop(limits::alloc_filled(bytes, None, max_read_bytes)?);
        let mut out = vec![T::default(); len];
        self.gather(&mut out, 1, |file, header| {
            let (info, values) = memo.values(file, header, |i| read(i, file))?;
            Ok((info.dims().to_vec(), values))
        })?;
        Ok(out)
    }

    /// Copy the parts into `out`, where an element has `width` items.
    fn gather<T: Clone>(
        &self,
        out: &mut [T],
        width: usize,
        read: impl Fn(&File, u64) -> Result<(Vec<u64>, Vec<T>), OxiH5Error>,
    ) -> Result<(), OxiH5Error> {
        let bad = |what: &str| OxiH5Error::Format(format!("virtual dataset: {what}"));
        let mut last = None;
        for part in &self.parts {
            // Several regions in a row often come from one source.
            let id = (part.header, part.file.data.as_ptr());
            let (dims, data) = match last.take() {
                Some((source, content)) if source == id => content,
                _ => read(&part.file, part.header)?,
            };
            let mut from = selection_runs(&part.source, &dims)?.into_iter();
            let mut run = (0, 0);
            for (mut to, mut len) in selection_runs(&part.target, &self.dims)? {
                while len > 0 {
                    if run.1 == 0 {
                        run = from
                            .next()
                            .ok_or_else(|| bad("a source region smaller than its target"))?;
                    }
                    let n = len.min(run.1);
                    let source = data
                        .get(run.0 * width..(run.0 + n) * width)
                        .ok_or_else(|| bad("a source with too little data"))?;
                    out.get_mut(to * width..(to + n) * width)
                        .ok_or_else(|| bad("a region outside the dataset"))?
                        .clone_from_slice(source);
                    run = (run.0 + n, run.1 - n);
                    to += n;
                    len -= n;
                }
            }
            if run.1 > 0 || from.next().is_some() {
                return Err(bad("a source region larger than its target"));
            }
            last = Some((id, (dims, data)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::numbered;

    #[test]
    fn a_name_can_have_the_number_of_the_block() {
        assert_eq!(numbered("part-%b.h5", 12), ("part-12.h5".into(), true));
        assert_eq!(numbered("100%%b%", 3), ("100%b%".into(), false));
    }
}
