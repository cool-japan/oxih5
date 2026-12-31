//! Adding attributes to an object, in its header or in dense storage.

use super::changes::Changes;
use super::dense::{self, DenseKind, Item};
use super::fractal_heap::ATTRIBUTES;
use super::object_header::{HeaderMessage, ObjectHeader};
use super::UNDEFINED;
use oxih5_core::OxiH5Error;

const ATTRIBUTE: u16 = 0x000C;
const ATTRIBUTE_INFO: u16 = 0x0015;
/// Attributes in a header, unless it says otherwise.
const MAX_COMPACT: u16 = 8;
/// A longer message does not fit into a header.
const MAX_MESSAGE: usize = 65_520;
/// Order of an attribute whose object does not track it.
const NO_ORDER: u16 = u16::MAX;

const KIND: DenseKind = DenseKind {
    heap: ATTRIBUTES,
    trees: [8, 9],
    name_record: |hash, id, order| {
        [id, &[0], &(order as u32).to_le_bytes(), &hash.to_le_bytes()].concat()
    },
    order_record: |id, order| [id, &[0], &(order as u32).to_le_bytes()].concat(),
    hash_at: 13,
    id_at: 0,
    order_at: (9, 4),
    name,
};

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("attributes: {what}"))
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

/// The name in an attribute message.
fn name(message: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
    // Version, flags, sizes of name, datatype and dataspace; in version 3 also
    // the character set.
    let start = if message.first() == Some(&3) { 9 } else { 8 };
    let len = message.get(2..4).map_or(0, uint) as usize;
    let field = message
        .get(start..start + len)
        .ok_or_else(|| bad("a message shorter than its name"))?;
    Ok(field.split(|&b| b == 0).next().unwrap_or(field).to_vec())
}

/// Give the object with this header attributes, replacing those with the same
/// names. `attributes` are names and attribute messages without shared parts.
/// The caller writes the header afterwards.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the header is damaged, or when an attribute is
/// larger than 64 KiB and the header of version 1, which has no other place for
/// it; [`OxiH5Error::NotImplemented`] for replacing an attribute that shares
/// its message with other objects.
pub fn set_attributes(
    changes: &mut Changes<'_>,
    header: &mut ObjectHeader,
    attributes: &[(String, Vec<u8>)],
) -> Result<(), OxiH5Error> {
    if attributes.is_empty() {
        return Ok(());
    }
    let info_message = header.message(ATTRIBUTE_INFO);
    if header.version() == 1 && info_message.is_none() {
        for (name, message) in attributes {
            if message.len() > MAX_MESSAGE {
                return Err(bad(format!(
                    "'{name}' has {} bytes, and the header of an object in the oldest format \
                     holds at most 64 KiB",
                    message.len()
                )));
            }
            put(header, name, message, 0)?;
        }
        return Ok(());
    }

    let (tracked, indexed) = (header.tracks_order(), header.indexes_order());
    let mut info = match info_message {
        Some(m) => m.data.clone(),
        None => {
            let mut info = vec![0, u8::from(tracked) | u8::from(indexed) << 1];
            info.resize(if tracked { 4 } else { 2 }, 0);
            info.resize(info.len() + if indexed { 24 } else { 16 }, 0xFF);
            header.messages.push(HeaderMessage {
                kind: ATTRIBUTE_INFO,
                flags: 0,
                order: 0,
                data: info.clone(),
            });
            info
        }
    };
    let flags = info.get(1).copied().unwrap_or(0);
    let (tracked, indexed) = (flags & 1 != 0, flags & 2 != 0);
    let addresses_at = if tracked { 4 } else { 2 };
    let count = if indexed { 3 } else { 2 };
    if info.len() < addresses_at + count * 8 {
        return Err(bad("attribute information too short"));
    }
    let mut addresses = [UNDEFINED; 3];
    for (i, address) in addresses.iter_mut().enumerate().take(count) {
        *address = uint(&info[addresses_at + i * 8..][..8]);
    }
    let mut next = if tracked { uint(&info[2..4]) as u16 } else { 0 };
    let mut take_order = || -> Result<u16, OxiH5Error> {
        if !tracked {
            return Ok(NO_ORDER);
        }
        let order = next;
        next = next
            .checked_add(1)
            .ok_or_else(|| bad("more than 65535 with a tracked order"))?;
        Ok(order)
    };

    let mut left = attributes;
    let mut items = Vec::new();
    if addresses[0] == UNDEFINED {
        let most = usize::from(header.max_compact_attributes().unwrap_or(MAX_COMPACT));
        while let Some(((name, message), rest)) = left.split_first() {
            let present = header.messages.iter().filter(|m| m.kind == ATTRIBUTE);
            let replaces = position(header, name)?.is_some();
            if message.len() > MAX_MESSAGE || (!replaces && present.count() >= most) {
                break;
            }
            let order = if replaces { 0 } else { take_order()? };
            put(header, name, message, order)?;
            left = rest;
        }
        if !left.is_empty() {
            // Those in the header move along.
            for m in header.messages.iter().filter(|m| m.kind == ATTRIBUTE) {
                if m.flags & 0x02 != 0 {
                    return Err(OxiH5Error::NotImplemented(
                        "moving an attribute that other objects share".into(),
                    ));
                }
                let name = String::from_utf8(name(&m.data)?)
                    .map_err(|_| bad("a name that is not UTF-8"))?;
                items.push(Item {
                    name,
                    order: u64::from(if tracked { m.order } else { NO_ORDER }),
                    message: m.data.clone(),
                });
            }
            header.messages.retain(|m| m.kind != ATTRIBUTE);
        }
    }
    if !left.is_empty() {
        let old = if addresses[0] == UNDEFINED {
            Vec::new()
        } else {
            dense::orders(changes, KIND, addresses)?
        };
        for (name, message) in left {
            // One with the same name keeps its place in the order.
            let same = |i: &&mut Item| i.name == *name;
            if let Some(item) = items.iter_mut().find(same) {
                item.message = message.clone();
                continue;
            }
            let order = match old.iter().find(|(old, _)| old == name.as_bytes()) {
                Some((_, order)) => *order,
                None => u64::from(take_order()?),
            };
            items.push(Item {
                name: name.clone(),
                order,
                message: message.clone(),
            });
        }
        let addresses = dense::add(changes, KIND, addresses, indexed, &items)?;
        for (i, address) in addresses.iter().enumerate().take(count) {
            info[addresses_at + i * 8..][..8].copy_from_slice(&address.to_le_bytes());
        }
    }
    if tracked {
        info[2..4].copy_from_slice(&next.to_le_bytes());
    }
    header.replace(ATTRIBUTE_INFO, info)
}

fn position(header: &ObjectHeader, wanted: &str) -> Result<Option<usize>, OxiH5Error> {
    for (i, m) in header.messages.iter().enumerate() {
        // The name of a shared message is elsewhere, and cannot be compared.
        if m.kind == ATTRIBUTE && m.flags & 0x02 == 0 && name(&m.data)? == wanted.as_bytes() {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

/// Put an attribute into the header.
fn put(
    header: &mut ObjectHeader,
    name: &str,
    message: &[u8],
    order: u16,
) -> Result<(), OxiH5Error> {
    match position(header, name)? {
        Some(i) => header.messages[i].data = message.to_vec(),
        None => header.messages.push(HeaderMessage {
            kind: ATTRIBUTE,
            flags: 0,
            order,
            data: message.to_vec(),
        }),
    }
    Ok(())
}
