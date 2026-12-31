//! Adding links to a group, however it stores them.

use super::changes::Changes;
use super::dense::{self, DenseKind, Item};
use super::fractal_heap::LINKS;
use super::object_header::{HeaderMessage, ObjectHeader};
use super::symbol_table::{self, Value};
use super::UNDEFINED;
use crate::context::ParseContext;
use crate::group::{list_all_entries, SymTabLink};
use crate::link_msg::parse_link;
use oxih5_core::OxiH5Error;

const LINK_INFO: u16 = 0x0002;
const LINK: u16 = 0x0006;
const GROUP_INFO: u16 = 0x000A;
const SYMBOL_TABLE: u16 = 0x0011;
/// Links in a header, unless the group says otherwise.
const MAX_COMPACT: u16 = 8;
/// A longer message does not fit into a header.
const MAX_MESSAGE: usize = 65_520;

/// What a new link leads to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkTarget {
    /// The object whose header has this address.
    Hard(u64),
    /// A path in this file.
    Soft(String),
    /// An object in another file.
    External {
        /// Name of the file.
        file: String,
        /// Path of the object in it.
        path: String,
    },
}

const KIND: DenseKind = DenseKind {
    heap: LINKS,
    trees: [5, 6],
    name_record: |hash, id, _| [&hash.to_le_bytes(), id].concat(),
    order_record: |id, order| [&order.to_le_bytes(), id].concat(),
    hash_at: 0,
    id_at: 4,
    order_at: (0, 8),
    name: |message| {
        Ok(parse_link(message, &ParseContext::default_v0())?
            .name
            .into_bytes())
    },
};

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("group: {what}"))
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// A link message, version 1.
fn message(name: &str, target: &LinkTarget, order: Option<u64>) -> Result<Vec<u8>, OxiH5Error> {
    let width: u8 = match name.len() {
        0..=0xFF => 0,
        0x100..=0xFFFF => 1,
        _ => return Err(bad("a link name of over 64 KiB")),
    };
    let kind = match target {
        LinkTarget::Hard(_) => 0,
        LinkTarget::Soft(_) => 1,
        LinkTarget::External { .. } => 64,
    };
    let utf8 = !name.is_ascii();
    let flags = width
        | if order.is_some() { 0x04 } else { 0 }
        | if kind != 0 { 0x08 } else { 0 }
        | if utf8 { 0x10 } else { 0 };
    let mut out = vec![1, flags];
    if kind != 0 {
        out.push(kind);
    }
    if let Some(order) = order {
        out.extend_from_slice(&order.to_le_bytes());
    }
    if utf8 {
        out.push(1);
    }
    out.extend_from_slice(&(name.len() as u64).to_le_bytes()[..1 << width]);
    out.extend_from_slice(name.as_bytes());
    let mut value = |bytes: &[u8]| -> Result<(), OxiH5Error> {
        let len = u16::try_from(bytes.len()).map_err(|_| bad("a link value of over 64 KiB"))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(bytes);
        Ok(())
    };
    match target {
        LinkTarget::Hard(address) => out.extend_from_slice(&address.to_le_bytes()),
        LinkTarget::Soft(path) => value(path.as_bytes())?,
        LinkTarget::External { file, path } => {
            // Version and flags, then two strings that end with a zero.
            let mut both = vec![0];
            both.extend_from_slice(file.as_bytes());
            both.push(0);
            both.extend_from_slice(path.as_bytes());
            both.push(0);
            value(&both)?;
        }
    }
    Ok(out)
}

/// Add links to the group with this header. The caller has made sure that the
/// names are not in use, and writes the header afterwards.
///
/// `k` are the superblock's numbers for the nodes of symbol tables: that of
/// leaves and that of internal nodes.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the group is damaged, a name is too long, or the
/// object is no group.
pub fn add_links(
    changes: &mut Changes<'_>,
    header: &mut ObjectHeader,
    k: [u16; 2],
    links: &[(String, LinkTarget)],
) -> Result<(), OxiH5Error> {
    if links.is_empty() {
        return Ok(());
    }
    if header.message(LINK_INFO).is_none() {
        let table = header
            .message(SYMBOL_TABLE)
            .and_then(|m| m.data.get(..16))
            .map(|d| [uint(&d[..8]), uint(&d[8..])])
            .ok_or_else(|| bad("neither a symbol table nor link information"))?;
        let values: Option<Vec<(&str, Value<'_>)>> = links
            .iter()
            .map(|(name, target)| match target {
                LinkTarget::Hard(address) => Some((name.as_str(), Value::Hard(*address))),
                LinkTarget::Soft(path) => Some((name.as_str(), Value::Soft(path))),
                LinkTarget::External { .. } => None,
            })
            .collect();
        if let Some(values) = values {
            return symbol_table::add(changes, table, k, values.into_iter());
        }
        let mut all = convert(changes, header, table)?;
        all.extend_from_slice(links);
        return add_messages(changes, header, &all);
    }
    add_messages(changes, header, links)
}

/// Prepare a group with a symbol table for link messages, which can also express
/// external links, and return the links it has. Like libhdf5, leave the table in the file, because the
/// group's parent refers to it.
fn convert(
    changes: &Changes<'_>,
    header: &mut ObjectHeader,
    [tree, heap]: [u64; 2],
) -> Result<Vec<(String, LinkTarget)>, OxiH5Error> {
    let mut links = Vec::new();
    for (name, link) in list_all_entries(changes.original(), tree, heap)? {
        let target = match link? {
            SymTabLink::Hard(address) => LinkTarget::Hard(address),
            SymTabLink::Soft(path) => LinkTarget::Soft(path),
        };
        links.push((name, target));
    }
    header.messages.retain(|m| m.kind != SYMBOL_TABLE);
    let mut info = vec![0; 2];
    info.extend_from_slice(&[0xFF; 16]);
    for (kind, data) in [(LINK_INFO, info), (GROUP_INFO, vec![0; 2])] {
        header.messages.push(HeaderMessage {
            kind,
            flags: if kind == GROUP_INFO { 1 } else { 0 },
            order: 0,
            data,
        });
    }
    Ok(links)
}

fn add_messages(
    changes: &mut Changes<'_>,
    header: &mut ObjectHeader,
    links: &[(String, LinkTarget)],
) -> Result<(), OxiH5Error> {
    let mut info = header
        .message(LINK_INFO)
        .map(|m| m.data.clone())
        .ok_or_else(|| bad("no link information"))?;
    let flags = info.get(1).copied().unwrap_or(0);
    let (tracked, indexed) = (flags & 1 != 0, flags & 2 != 0);
    let addresses_at = if tracked { 10 } else { 2 };
    let count = if indexed { 3 } else { 2 };
    if info.len() < addresses_at + count * 8 {
        return Err(bad("link information too short"));
    }
    let mut addresses = [UNDEFINED; 3];
    for (i, address) in addresses.iter_mut().enumerate().take(count) {
        *address = uint(&info[addresses_at + i * 8..][..8]);
    }
    let mut next = if tracked { uint(&info[2..10]) } else { 0 };

    let mut items = Vec::with_capacity(links.len());
    for (name, target) in links {
        items.push(Item {
            name: name.clone(),
            order: next,
            message: message(name, target, tracked.then_some(next))?,
        });
        next += 1;
    }
    if tracked {
        info[2..10].copy_from_slice(&next.to_le_bytes());
    }

    let most = header
        .message(GROUP_INFO)
        .filter(|m| m.data.get(1).is_some_and(|flags| flags & 1 != 0))
        .and_then(|m| m.data.get(2..4))
        .map_or(MAX_COMPACT, |b| uint(b) as u16);
    let present = header.messages.iter().filter(|m| m.kind == LINK).count();
    let fits = present + items.len() <= usize::from(most)
        && items.iter().all(|i| i.message.len() <= MAX_MESSAGE);
    if addresses[0] == UNDEFINED && fits {
        for item in items {
            header.messages.push(HeaderMessage {
                kind: LINK,
                flags: 0,
                order: 0,
                data: item.message,
            });
        }
        return header.replace(LINK_INFO, info);
    }

    if addresses[0] == UNDEFINED {
        // Those in the header move along.
        let mut all = Vec::new();
        for m in header.messages.iter().filter(|m| m.kind == LINK) {
            let link = parse_link(&m.data, &ParseContext::default_v0())?;
            // Without the padding of version-1 headers.
            all.push(Item {
                message: m.data.clone(),
                name: link.name,
                order: link.creation_order.unwrap_or(0),
            });
        }
        all.append(&mut items);
        items = all;
        header.messages.retain(|m| m.kind != LINK);
    }
    let addresses = dense::add(changes, KIND, addresses, indexed, &items)?;
    for (i, address) in addresses.iter().enumerate().take(count) {
        info[addresses_at + i * 8..][..8].copy_from_slice(&address.to_le_bytes());
    }
    header.replace(LINK_INFO, info)
}
