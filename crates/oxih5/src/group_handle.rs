//! `Group` — a handle to a group within an open HDF5 file.
//!
//! Extracted from `lib.rs` to keep individual source files under the 2000-line
//! limit.  Handles both old-style groups (symbol-table B-tree + SNOD + local
//! heap) and new-style groups (Link messages 0x0006).

use oxih5_core::{Attribute, Dataset, OxiH5Error};
use oxih5_format::header;

use crate::links::{list_children, ChildLink, GroupRef};
use crate::reader::read_attributes;
use crate::{AttrView, DatasetInfo, DimSelection, File, Hyperslab};

/// A handle to a group within an HDF5 file.
pub struct Group {
    /// Name of this group (last path segment, or `"/"` for root).
    pub name: String,
    pub(crate) object_header_address: u64,
    pub(crate) btree_address: u64,
    pub(crate) heap_address: u64,
    /// `true` when this is a new-style group that uses Link messages (0x0006)
    /// instead of the old-style Symbol Table / B-tree / SNOD mechanism.
    pub(crate) new_style: bool,
    /// The file that has the group.
    pub(crate) file: File,
}

impl Group {
    /// This group as a style-agnostic reference for the link resolvers.
    pub(crate) fn as_ref(&self) -> GroupRef {
        GroupRef::new(
            self.object_header_address,
            if self.new_style {
                None
            } else {
                Some((self.btree_address, self.heap_address))
            },
        )
    }

    /// List names of all datasets in this group.
    ///
    /// External links are not followed, so what they lead to is not listed;
    /// [`Group::member_names`] has their names.
    pub fn datasets(&self) -> Result<Vec<String>, OxiH5Error> {
        self.list_entries_by_type(false)
    }

    /// List names of all sub-groups in this group, without external links, as
    /// for [`Group::datasets`].
    pub fn groups(&self) -> Result<Vec<String>, OxiH5Error> {
        self.list_entries_by_type(true)
    }

    /// List the names of all members of this group, whatever they are.
    ///
    /// Unlike [`Group::datasets`] and [`Group::groups`], this does not look at
    /// what a link leads to, so soft and external links whose target is missing
    /// are listed too.
    pub fn member_names(&self) -> Result<Vec<String>, OxiH5Error> {
        Ok(crate::links::list_children(&self.file.data, self.as_ref())?
            .into_iter()
            .map(|(name, _)| name)
            .collect())
    }

    /// Read a dataset by name from this group (one level only — no path traversal).
    pub fn dataset(&self, name: &str) -> Result<Dataset, OxiH5Error> {
        let (file, info) = self.locate_dataset(name)?;
        info.into_dataset(&file)
    }

    /// Shape, datatype and storage of a dataset in this group, without reading
    /// its values.
    ///
    /// # Errors
    ///
    /// Those of [`File::dataset_info`].
    pub fn dataset_info(&self, name: &str) -> Result<DatasetInfo, OxiH5Error> {
        Ok(self.locate_dataset(name)?.1)
    }

    fn locate_dataset(&self, name: &str) -> Result<(File, DatasetInfo), OxiH5Error> {
        self.file
            .locate_dataset_from(self.as_ref(), self.member(name)?)
    }

    /// `name`, unless it is a path.
    fn member<'a>(&self, name: &'a str) -> Result<&'a str, OxiH5Error> {
        if name.is_empty() || name.contains('/') {
            return Err(OxiH5Error::NotFound(name.to_string()));
        }
        Ok(name)
    }

    /// Navigate to a named sub-group within this group (one level only).
    ///
    /// Returns a `Group` handle for the child with the given name.
    /// Supports hard links and soft links.  For external links that point to a
    /// group in another file, the external file is opened and the target group
    /// is returned.
    pub fn group(&self, name: &str) -> Result<Group, OxiH5Error> {
        self.file
            .group_from(self.as_ref(), self.member(name)?, name)
    }

    /// Read a sub-region of a dataset by name within this group using lazy chunk loading.
    ///
    /// `ranges` specifies one `Range<usize>` per dimension.
    /// For chunked datasets only the chunks overlapping `ranges` are decompressed.
    pub fn dataset_slice(
        &self,
        name: &str,
        ranges: &[std::ops::Range<usize>],
    ) -> Result<Dataset, OxiH5Error> {
        let (file, info) = self.locate_dataset(name)?;
        info.into_slice(&file, ranges)
    }

    /// Read a sub-region of a dataset in this group using a strided HDF5 hyperslab selection.
    ///
    /// Each [`DimSelection`] specifies `start`/`stride`/`count`/`block` for one dimension.
    pub fn dataset_hyperslab(
        &self,
        name: &str,
        selection: &[DimSelection],
    ) -> Result<Dataset, OxiH5Error> {
        let (file, info) = self.locate_dataset(name)?;
        let dims = selection.to_vec();
        info.into_hyperslab(&file, &Hyperslab { dims })
    }

    /// List all attributes attached to this group.
    pub fn attrs(&self) -> Result<Vec<Attribute>, OxiH5Error> {
        read_attributes(&self.file.data, self.object_header_address)
    }

    /// Return `AttrView` wrappers for all attributes attached to this group.
    ///
    /// Each `AttrView` owns its `Attribute` data and borrows the file bytes
    /// from this `Group` handle for the duration of the returned views' lifetime.
    pub fn attr_views(&self) -> Result<Vec<AttrView<'_>>, OxiH5Error> {
        let attrs = read_attributes(&self.file.data, self.object_header_address)?;
        Ok(attrs
            .into_iter()
            .map(|a| AttrView::new(a, &self.file.data))
            .collect())
    }

    /// List all entries in this group, partitioned by whether they are groups.
    ///
    /// `want_groups = true`  → return sub-group names
    /// `want_groups = false` → return dataset names
    ///
    /// Works the same way for both group storage styles: soft links are
    /// resolved and then classified by what they point at, so an alias appears
    /// in the same list as its target.  Links that cannot be resolved (dangling
    /// or cyclic) are silently skipped, and external links are excluded from
    /// listings entirely.
    fn list_entries_by_type(&self, want_groups: bool) -> Result<Vec<String>, OxiH5Error> {
        let me = self.as_ref();
        let children = list_children(&self.file.data, me)?;
        let mut names = Vec::with_capacity(children.len());

        for (name, link) in children {
            let entry_name = name.trim_start_matches('/').to_string();
            if entry_name.is_empty() {
                continue;
            }
            let addr = match link {
                ChildLink::Hard(address) => address,
                ChildLink::Soft(path) => match self.file.locate_here(me, &path) {
                    Ok(address) => address,
                    Err(_) => continue,
                },
                ChildLink::External { .. } | ChildLink::UserDefined(_) => continue,
            };
            let Ok(messages) = header::parse_messages(&self.file.data, addr) else {
                continue;
            };
            // A committed datatype is neither: only a dataset has a layout.
            let wanted = if want_groups {
                messages
                    .iter()
                    .any(|m| matches!(m.msg_type, 0x0002 | 0x0006 | 0x0011))
            } else {
                messages.iter().any(|m| m.msg_type == 0x0008)
            };
            if wanted {
                names.push(entry_name);
            }
        }

        Ok(names)
    }
}
