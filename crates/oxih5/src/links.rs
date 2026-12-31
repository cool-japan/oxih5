//! Finding objects by path.
//!
//! HDF5 has two unrelated ways to store a group's members:
//!
//! * **New-style** (`libver='latest'`): Link messages (0x0006) in the object
//!   header, or a fractal heap referenced by a Link Info message (0x0002).
//!   Each link carries an explicit type — hard, soft or external.
//! * **Old-style** (h5py's *default* `libver`): a version-1 B-tree over SNOD
//!   symbol-table nodes plus a local heap.  A symbol-table entry has no link
//!   type field: a soft link is one whose *cache type* is 2, whose object
//!   header address is the undefined-address sentinel (`u64::MAX`), and whose
//!   value is a path stored in the group's local heap.
//!
//! A path may cross groups of both styles, and a soft link's target is just a
//! path.  [`GroupRef`] erases the difference, [`lookup_child`] is one step of a
//! path, [`resolve_path_target`] walks a path within a file, and
//! [`File::locate`] goes on into other files where external links lead there.

use oxih5_core::OxiH5Error;
use oxih5_format::context::ParseContext;
use oxih5_format::{group, header, superblock};

use crate::file::ExternalData;
use crate::reader::find_symbol_table_addresses;
use crate::File;

/// A group, identified by its object header and by how its members are indexed.
///
/// Constructed either from an object-header address via [`GroupRef::at`], or
/// directly by a [`crate::Group`] handle that already knows its own addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GroupRef {
    /// Absolute file address of this group's object header.
    pub(crate) header: u64,
    /// `Some((btree_address, heap_address))` for an old-style symbol-table
    /// group; `None` for a new-style Link-message group.
    pub(crate) symbol_table: Option<(u64, u64)>,
}

impl GroupRef {
    /// Classify the group whose object header lives at `header_addr`.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotFound`] when the object is not a group.
    pub(crate) fn at(file_data: &[u8], header_addr: u64) -> Result<Self, OxiH5Error> {
        let msgs = header::parse_messages(file_data, header_addr)?;
        let symbol_table = find_symbol_table_addresses(&msgs);
        // An old-style group is identified by its Symbol Table message, a
        // new-style group by Link / Link Info messages.
        if symbol_table.is_none() && !msgs.iter().any(|m| matches!(m.msg_type, 0x0002 | 0x0006)) {
            return Err(OxiH5Error::NotFound(format!(
                "the object at {header_addr:#x} is not a group"
            )));
        }
        Ok(GroupRef {
            header: header_addr,
            symbol_table,
        })
    }

    /// Build a reference from addresses a caller already holds.
    pub(crate) fn new(header: u64, symbol_table: Option<(u64, u64)>) -> Self {
        GroupRef {
            header,
            symbol_table,
        }
    }

    /// The root group of `file_data`.
    pub(crate) fn root(file_data: &[u8]) -> Result<Self, OxiH5Error> {
        let sb = superblock::parse(file_data)?;
        sb.require_wide_addresses()?;
        let header = sb.root_object_header_address;
        let msgs = header::parse_messages(file_data, header)?;
        Ok(GroupRef::new(header, find_symbol_table_addresses(&msgs)))
    }
}

/// What a name resolves to inside a group, independent of storage style.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ChildLink {
    /// A hard link: the object header address of the target.
    Hard(u64),
    /// A soft link: an in-file path, absolute (`/a/b`) or relative to the group
    /// that holds the link.
    Soft(String),
    /// An external link: a path inside another file.
    External { file: String, path: String },
    /// A link of an application's own type, which cannot be followed.
    UserDefined(u8),
}

/// Look up `name` among the children of `group`.
///
/// This is the one place that knows the difference between the two group
/// storage styles; every path-walking routine below is written in terms of it.
pub(crate) fn lookup_child(
    file_data: &[u8],
    group: GroupRef,
    name: &str,
) -> Result<ChildLink, OxiH5Error> {
    match group.symbol_table {
        Some((btree, heap)) => match group::find_entry(file_data, btree, heap, name)? {
            group::SymTabLink::Hard(address) => Ok(ChildLink::Hard(address)),
            group::SymTabLink::Soft(path) => Ok(ChildLink::Soft(path)),
        },
        None => {
            let ctx = parse_context(file_data)?;
            group::find_new_style_link(file_data, group.header, name, &ctx)?
                .map(|pl| child_link_of(&pl.link))
                .ok_or_else(|| OxiH5Error::NotFound(name.to_string()))
        }
    }
}

/// List every child of `group` as `(name, link)` pairs, in either style.
pub(crate) fn list_children(
    file_data: &[u8],
    group: GroupRef,
) -> Result<Vec<(String, ChildLink)>, OxiH5Error> {
    match group.symbol_table {
        Some((btree, heap)) => Ok(group::list_entries(file_data, btree, heap)?
            .into_iter()
            .map(|(name, link)| {
                let child = match link {
                    group::SymTabLink::Hard(address) => ChildLink::Hard(address),
                    group::SymTabLink::Soft(path) => ChildLink::Soft(path),
                };
                (name, child)
            })
            .collect()),
        None => {
            Ok(
                group::list_new_style_links(file_data, group.header, &parse_context(file_data)?)?
                    .into_iter()
                    .map(|pl| {
                        let child = child_link_of(&pl.link);
                        (pl.name, child)
                    })
                    .collect(),
            )
        }
    }
}

fn parse_context(file_data: &[u8]) -> Result<ParseContext, OxiH5Error> {
    let sb = superblock::parse(file_data)?;
    Ok(ParseContext::new(
        sb.size_of_offsets,
        sb.size_of_lengths,
        sb.base_address,
    ))
}

fn child_link_of(link: &oxih5_core::Link) -> ChildLink {
    match link {
        oxih5_core::Link::Hard { address } => ChildLink::Hard(*address),
        oxih5_core::Link::Soft { path } => ChildLink::Soft(path.clone()),
        oxih5_core::Link::External { file, path } => ChildLink::External {
            file: file.clone(),
            path: path.clone(),
        },
        oxih5_core::Link::UserDefined { kind } => ChildLink::UserDefined(*kind),
    }
}

/// Where a path leads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Target {
    /// An object header address within the same file.
    Local(u64),
    /// A path in another file: that of the external link and what was left of
    /// the original path behind it.
    External { file: String, path: String },
}

/// Cycle guard for link resolution.
///
/// Keyed by `(starting group's object header, path)` rather than by path alone:
/// a *relative* soft link value such as `"inner"` is a different target in
/// every group that holds one, so the path on its own does not identify a
/// resolution step.
pub(crate) type VisitedLinks = std::collections::HashSet<(u64, String)>;

/// Resolve `path` against `base`, following hard and soft links through groups
/// of either storage style, up to the first external link.
///
/// A path beginning with `/` is resolved from the file root; any other path is
/// resolved from `base`, which is how libhdf5 interprets a relative soft-link
/// value — relative to the group that holds the link.
pub(crate) fn resolve_path_target(
    file_data: &[u8],
    base: GroupRef,
    path: &str,
    visited: &mut VisitedLinks,
) -> Result<Target, OxiH5Error> {
    let start = if path.starts_with('/') {
        GroupRef::root(file_data)?
    } else {
        base
    };

    if !visited.insert((start.header, path.to_string())) {
        return Err(OxiH5Error::Format(format!(
            "soft link cycle detected at path '{path}'"
        )));
    }

    // As in libhdf5, "." names the group it stands in.
    let mut segments = path.split('/').filter(|s| !s.is_empty() && *s != ".");
    let mut header = start.header;
    let mut current = Some(start);
    while let Some(segment) = segments.next() {
        let group = match current.take() {
            Some(group) => group,
            None => GroupRef::at(file_data, header).map_err(|e| match e {
                OxiH5Error::NotFound(_) => OxiH5Error::NotFound(format!(
                    "'{path}': what should contain '{segment}' is not a group"
                )),
                other => other,
            })?,
        };
        let child = lookup_child(file_data, group, segment).map_err(|e| match e {
            OxiH5Error::NotFound(_) => {
                OxiH5Error::NotFound(format!("'{path}': segment '{segment}' not found"))
            }
            other => other,
        })?;

        let target = match child {
            ChildLink::Hard(address) => Target::Local(address),
            // The nested value is resolved relative to the group that holds it,
            // not relative to wherever this walk began.
            ChildLink::Soft(nested) => resolve_path_target(file_data, group, &nested, visited)?,
            ChildLink::External { file, path } => Target::External { file, path },
            ChildLink::UserDefined(kind) => {
                return Err(OxiH5Error::NotImplemented(format!(
                    "'{path}': '{segment}' is a user-defined link of type {kind}"
                )))
            }
        };
        match target {
            Target::Local(address) => header = address,
            Target::External { file, mut path } => {
                for rest in segments {
                    path.push('/');
                    path.push_str(rest);
                }
                return Ok(Target::External { file, path });
            }
        }
    }
    Ok(Target::Local(header))
}

/// The most external links that one path can go through, as in libhdf5.
const MAX_EXTERNAL_LINKS: usize = 16;

impl File {
    /// Follow `path` from `base` to an object header, into other files where
    /// external links lead there. The result names the file that has the object.
    pub(crate) fn locate(&self, base: GroupRef, path: &str) -> Result<(File, u64), OxiH5Error> {
        let mut target = resolve_path_target(&self.data, base, path, &mut VisitedLinks::new())?;
        let mut file = self.clone();
        for _ in 0..=MAX_EXTERNAL_LINKS {
            let (name, path) = match target {
                Target::Local(header) => return Ok((file, header)),
                Target::External { file, path } => (file, path),
            };
            let resolved = resolve_external_path(&name, &file.source_dir);
            let not_found = |what: String, e: OxiH5Error| match e {
                OxiH5Error::NotFound(_) | OxiH5Error::Io(_) => {
                    OxiH5Error::NotFound(format!("{what}: {e}"))
                }
                other => other,
            };
            let next = file.open_beside(&resolved).map_err(|e| {
                not_found(
                    format!("external link target file '{}'", resolved.display()),
                    e,
                )
            })?;
            target = GroupRef::root(&next.data)
                .and_then(|root| {
                    resolve_path_target(&next.data, root, &path, &mut VisitedLinks::new())
                })
                .map_err(|e| {
                    not_found(format!("external link {}::{path}", resolved.display()), e)
                })?;
            file = next;
        }
        Err(OxiH5Error::Format(format!(
            "'{path}' leads through more than {MAX_EXTERNAL_LINKS} external links"
        )))
    }

    /// Follow `path` from `base` to an object header in this file.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotImplemented`] when the path leaves the file, because
    /// what is there has no address in this one.
    pub(crate) fn locate_here(&self, base: GroupRef, path: &str) -> Result<u64, OxiH5Error> {
        match resolve_path_target(&self.data, base, path, &mut VisitedLinks::new())? {
            Target::Local(header) => Ok(header),
            Target::External { file, path: inner } => {
                let resolved = resolve_external_path(&file, &self.source_dir);
                Err(OxiH5Error::NotImplemented(format!(
                    "'{path}' is an external link to '{inner}' in '{}'; that target has no \
                     object-header address in this file",
                    resolved.display()
                )))
            }
        }
    }

    /// Open another file that belongs to this one, in the same way and with the
    /// same limit.
    pub(crate) fn open_beside(&self, path: &std::path::Path) -> Result<File, OxiH5Error> {
        let file = if self.data.is_mapped() {
            crate::open_mmap(path)?
        } else {
            crate::open(path)?
        };
        let origin = path.canonicalize().ok().map(std::sync::Arc::new);
        let external_data = match self.external_data {
            ExternalData::Anywhere => ExternalData::Anywhere,
            _ => file.external_data,
        };
        let file = File {
            origin,
            external_data,
            ..file
        };
        Ok(file.with_max_read_bytes(self.chunk_cache.max_read_bytes()))
    }
}

/// Resolve an external-link filename to an absolute `PathBuf`.
pub(crate) fn resolve_external_path(
    ext_file: &str,
    source_dir: &std::path::Path,
) -> std::path::PathBuf {
    source_dir.join(ext_file)
}
