use std::collections::HashSet;

use crate::btree_v2::parse_name_index;
use crate::context::ParseContext;
use crate::fractal_heap::FractalHeap;
use crate::link_msg::{parse_link, parse_link_info, ParsedLink};
use crate::snod::{SymTabCache, SymTabEntry};
use crate::{btree, heap, snod};
use oxih5_core::OxiH5Error;

/// What a symbol-table entry in an old-style group points at.
///
/// Old-style groups (`libver='earliest'`, which is h5py's default) index their
/// members with a version-1 B-tree over SNOD symbol-table nodes.  Unlike a
/// new-style Link message, a symbol-table entry has no link-type field: a hard
/// link and a soft link are distinguished by the entry's *cache type*, and a
/// soft link's value is not an address at all but a path held in the group's
/// local heap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymTabLink {
    /// A hard link: the absolute file address of the target's object header.
    Hard(u64),
    /// A soft link: the path stored in the group's local heap.  It may be
    /// absolute (`/a/b`) or relative to the group holding the link (`b`).
    Soft(String),
}

/// Decode one symbol-table entry into the link it represents.
///
/// `local_heap` must be the local heap of the group that owns the entry, since
/// a soft link's value is stored there.
fn entry_to_link(
    entry: &SymTabEntry,
    local_heap: &heap::LocalHeap<'_>,
) -> Result<SymTabLink, OxiH5Error> {
    match entry.cache {
        SymTabCache::SoftLink { link_value_offset } => {
            let target = local_heap.name_at(link_value_offset as usize)?;
            Ok(SymTabLink::Soft(target.to_string()))
        }
        _ => {
            if entry.object_header_address == u64::MAX {
                // An undefined address with a cache type that does not explain
                // it: report that rather than passing the sentinel on as if it
                // were a real file offset.
                return Err(OxiH5Error::Format(format!(
                    "symbol table entry has an undefined object header address \
                     but cache type {:?}, which does not carry a link value",
                    entry.cache
                )));
            }
            Ok(SymTabLink::Hard(entry.object_header_address))
        }
    }
}

/// List all non-empty dataset names in the root group by traversing the B-tree
/// and reading names from the local heap.
pub fn list_datasets(
    file_data: &[u8],
    btree_address: u64,
    heap_address: u64,
) -> Result<Vec<String>, OxiH5Error> {
    let local_heap = heap::parse(file_data, heap_address)?;
    let tree = btree::parse(file_data, btree_address)?;

    // T6: pre-size with a reasonable hint (8 entries per leaf is typical).
    let mut names = Vec::with_capacity(tree.leaf_addresses.len() * 8);
    for leaf_addr in &tree.leaf_addresses {
        let entries = snod::parse(file_data, *leaf_addr)?;
        for entry in entries {
            let name = local_heap.name_at(entry.name_offset as usize)?;
            if !name.is_empty() {
                names.push(name.to_string());
            }
        }
    }

    Ok(names)
}

/// Find an entry by name in an old-style group and return the link it holds.
///
/// This is the soft-link-aware counterpart of [`find_dataset`]: where that
/// function yields a bare object-header address (and so can only describe hard
/// links), this one distinguishes [`SymTabLink::Hard`] from
/// [`SymTabLink::Soft`] and reads the soft link's path out of the group's local
/// heap.
///
/// The `name` may be given with or without a leading `/`.
pub fn find_entry(
    file_data: &[u8],
    btree_address: u64,
    heap_address: u64,
    name: &str,
) -> Result<SymTabLink, OxiH5Error> {
    let local_heap = heap::parse(file_data, heap_address)?;
    let tree = btree::parse(file_data, btree_address)?;

    // Strip a leading "/" so callers can pass either "/temperature" or "temperature".
    let target = name.trim_start_matches('/');

    for leaf_addr in &tree.leaf_addresses {
        let entries = snod::parse(file_data, *leaf_addr)?;
        for entry in &entries {
            let entry_name = local_heap.name_at(entry.name_offset as usize)?;
            if entry_name == target {
                return entry_to_link(entry, &local_heap);
            }
        }
    }

    Err(OxiH5Error::NotFound(name.to_string()))
}

/// List every entry of an old-style group as `(name, link)` pairs.
///
/// Unlike [`list_datasets`], which reports names only, this keeps each entry's
/// link so callers can resolve soft links and classify entries without a second
/// traversal.  Entries whose name is empty are skipped; an entry whose link
/// cannot be decoded is skipped rather than aborting the whole listing, which
/// matches how the new-style listing treats an unparsable Link message.
pub fn list_entries(
    file_data: &[u8],
    btree_address: u64,
    heap_address: u64,
) -> Result<Vec<(String, SymTabLink)>, OxiH5Error> {
    let all = list_all_entries(file_data, btree_address, heap_address)?;
    Ok(all
        .into_iter()
        .filter_map(|(name, link)| Some((name, link.ok()?)))
        .collect())
}

/// A name in a symbol table and what it leads to.
type NamedEntry = (String, Result<SymTabLink, OxiH5Error>);

/// [`list_entries`] with the errors of links that cannot be decoded.
pub(crate) fn list_all_entries(
    file_data: &[u8],
    btree_address: u64,
    heap_address: u64,
) -> Result<Vec<NamedEntry>, OxiH5Error> {
    let local_heap = heap::parse(file_data, heap_address)?;
    let tree = btree::parse(file_data, btree_address)?;

    let mut out = Vec::with_capacity(tree.leaf_addresses.len() * 8);
    for leaf_addr in &tree.leaf_addresses {
        let entries = snod::parse(file_data, *leaf_addr)?;
        for entry in &entries {
            let name = local_heap.name_at(entry.name_offset as usize)?;
            if name.is_empty() {
                continue;
            }
            out.push((name.to_string(), entry_to_link(entry, &local_heap)));
        }
    }
    Ok(out)
}

/// Find a dataset by name and return its object-header address.
///
/// The `name` may be given with or without a leading `/`.
/// Only entries of the group identified by `btree_address` / `heap_address`
/// are searched.
///
/// This resolves **hard links only**.  A soft link has no object header of its
/// own, so it is reported as [`OxiH5Error::NotImplemented`] naming its target
/// rather than yielding the undefined-address sentinel; use [`find_entry`] and
/// resolve the returned path when soft links must be followed.
pub fn find_dataset(
    file_data: &[u8],
    btree_address: u64,
    heap_address: u64,
    name: &str,
) -> Result<u64, OxiH5Error> {
    match find_entry(file_data, btree_address, heap_address, name)? {
        SymTabLink::Hard(address) => Ok(address),
        SymTabLink::Soft(target) => Err(OxiH5Error::NotImplemented(format!(
            "'{name}' is a soft link to '{target}'; it has no object header address of its own"
        ))),
    }
}

/// List all links in a new-style group.
///
/// Handles both small groups (links stored directly as Link messages 0x0006
/// in the object header) and large groups (links stored in a fractal heap
/// referenced by a Link Info message 0x0002).
///
/// When a Link Info message with valid `fractal_heap_address` and
/// `name_index_address` is present, those heap-backed links take priority over
/// any directly-stored Link messages with the same name.
pub fn list_new_style_links(
    file_data: &[u8],
    object_header_addr: u64,
    ctx: &ParseContext,
) -> Result<Vec<ParsedLink>, OxiH5Error> {
    new_style_links(file_data, object_header_addr, None, ctx)
}

/// The link called `name` of a new-style group, without reading the others when
/// they are indexed.
pub fn find_new_style_link(
    file_data: &[u8],
    object_header_addr: u64,
    name: &str,
    ctx: &ParseContext,
) -> Result<Option<ParsedLink>, OxiH5Error> {
    let links = new_style_links(file_data, object_header_addr, Some(name), ctx)?;
    Ok(links.into_iter().find(|l| l.name == name))
}

/// The links of a new-style group; with a `wanted` name at least that one, if
/// the group has it.
fn new_style_links(
    file_data: &[u8],
    object_header_addr: u64,
    wanted: Option<&str>,
    ctx: &ParseContext,
) -> Result<Vec<ParsedLink>, OxiH5Error> {
    let messages = crate::header::parse_messages(file_data, object_header_addr)?;

    // Collect directly-stored Link (0x0006) messages first.
    let mut header_links: Vec<ParsedLink> = Vec::new();
    let mut link_info = None;

    for msg in &messages {
        match msg.msg_type {
            0x0006 => {
                header_links.push(parse_link(&msg.data, ctx)?);
            }
            0x0002 => {
                link_info = Some(parse_link_info(&msg.data, ctx)?);
            }
            _ => {}
        }
    }

    // Check whether we have a fractal-heap-backed link list.
    let heap_links: Vec<ParsedLink> = if let Some(info) = link_info {
        match (info.fractal_heap_address, info.name_index_address) {
            (Some(fh_addr), Some(ni_addr)) => {
                // T8: pass a borrow directly — no Arc or to_vec() copy.
                let fh = FractalHeap::parse(file_data, fh_addr, ctx.size_of_offsets)?;
                let hash = wanted.map(crate::checksum::link_name_hash);
                let mut raw_ids = parse_name_index(file_data, ni_addr, fh.heap_id_len(), hash)?;
                // In the order of the heap, so that it decodes no block twice.
                raw_ids.sort_by_cached_key(|id| fh.parse_heap_id(id).map_or(0, |(at, _)| at));
                let mut links = raw_ids
                    .iter()
                    .map(|id| parse_link(&fh.object(id)?, ctx))
                    .collect::<Result<Vec<_>, _>>()?;
                // The index is in the order of a hash. Give the order in which
                // the links were made, or else the order of their names.
                links.sort_by(|a, b| (a.creation_order, &a.name).cmp(&(b.creation_order, &b.name)));
                links
            }
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };

    // Merge: heap links take priority; then add header links not already present.
    if heap_links.is_empty() {
        return Ok(header_links);
    }

    let mut seen: HashSet<String> = heap_links.iter().map(|pl| pl.name.clone()).collect();
    let mut result = heap_links;
    for pl in header_links {
        if seen.insert(pl.name.clone()) {
            result.push(pl);
        }
    }

    Ok(result)
}

/// Check if an object header represents a new-style group (has a Link Info
/// message 0x0002 or Link messages 0x0006, and NO Symbol Table 0x0011).
pub fn is_new_style_group(file_data: &[u8], object_header_addr: u64) -> bool {
    let Ok(messages) = crate::header::parse_messages(file_data, object_header_addr) else {
        return false;
    };
    let has_symbol_table = messages.iter().any(|m| m.msg_type == 0x0011);
    if has_symbol_table {
        return false;
    }
    messages
        .iter()
        .any(|m| m.msg_type == 0x0006 || m.msg_type == 0x0002)
}
