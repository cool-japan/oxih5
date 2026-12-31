//! The attributes of an object, in its header or in "dense" storage.
//!
//! An object with more than eight attributes, or with one that does not fit
//! into its header, keeps them in a fractal heap with a version-2 B-tree as
//! index. The Attribute Info message says where these are.

use std::borrow::Cow;

use crate::fractal_heap::FractalHeap;
use crate::header::parse_messages;
use crate::message::parse_attribute;
use crate::shared;
use crate::superblock::{read_u16_le, read_u64_le};
use oxih5_core::{Attribute, OxiH5Error};

const DATASPACE: u16 = 0x0001;
const DATATYPE: u16 = 0x0003;
const ATTRIBUTE: u16 = 0x000C;
const ATTRIBUTE_INFO: u16 = 0x0015;

/// Where the dense attributes of an object are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttributeInfo {
    /// Whether the attributes know the order in which they were made.
    pub creation_order_tracked: bool,
    /// The fractal heap with the attribute messages; `None` when all of them
    /// are in the object header.
    pub heap_address: Option<u64>,
    /// The index by name.
    pub name_index_address: Option<u64>,
    /// The index by creation order.
    pub creation_order_index_address: Option<u64>,
}

/// Parse an Attribute Info message (type 0x0015).
///
/// ```text
/// version 1, flags 1 (bit 0: creation order tracked, bit 1: indexed)
/// largest creation order 2      only with bit 0
/// heap address 8, name index address 8
/// creation order index address 8      only with bit 1
/// ```
pub fn parse_attribute_info(body: &[u8]) -> Result<AttributeInfo, OxiH5Error> {
    let [version, flags, ..] = *body else {
        return Err(OxiH5Error::Format("attribute info: empty message".into()));
    };
    if version != 0 {
        return Err(OxiH5Error::Format(format!(
            "attribute info: unsupported version {version}"
        )));
    }
    let start = if flags & 1 != 0 { 4 } else { 2 };
    let address = |n: usize| -> Result<Option<u64>, OxiH5Error> {
        let address = read_u64_le(body, start + n * 8)?;
        Ok((address != u64::MAX).then_some(address))
    };
    Ok(AttributeInfo {
        creation_order_tracked: flags & 1 != 0,
        heap_address: address(0)?,
        name_index_address: address(1)?,
        creation_order_index_address: if flags & 2 != 0 { address(2)? } else { None },
    })
}

/// The body of an attribute message with a datatype and dataspace of its own.
///
/// Since version 2 either of them can be a note of where the real one is.
fn without_sharing<'a>(file: &[u8], body: &'a [u8]) -> Result<Cow<'a, [u8]>, OxiH5Error> {
    let shared = match body {
        [2 | 3, flags, ..] => flags & 3,
        _ => 0,
    };
    if shared == 0 {
        return Ok(Cow::Borrowed(body));
    }
    let truncated = || OxiH5Error::Format("attribute: truncated message".into());
    let sizes = [2, 4, 6].map(|at| read_u16_le(body, at).map(usize::from));
    let [name, datatype, dataspace] = sizes;
    let datatype_at = if body[0] == 3 { 9 } else { 8 } + name?;
    let dataspace_at = datatype_at + datatype?;
    let data_at = dataspace_at + dataspace?;
    let datatype = body.get(datatype_at..dataspace_at).ok_or_else(truncated)?;
    let dataspace = body.get(dataspace_at..data_at).ok_or_else(truncated)?;

    let datatype = if shared & 1 != 0 {
        shared::resolve(file, DATATYPE, datatype)?
    } else {
        datatype.to_vec()
    };
    let dataspace = if shared & 2 != 0 {
        shared::resolve(file, DATASPACE, dataspace)?
    } else {
        dataspace.to_vec()
    };
    let size = |part: &[u8]| {
        u16::try_from(part.len())
            .map(u16::to_le_bytes)
            .map_err(|_| OxiH5Error::Format("attribute: shared part over 64 KiB".into()))
    };
    let mut out = body[..datatype_at].to_vec();
    out[1] &= !3;
    out[4..6].copy_from_slice(&size(&datatype)?);
    out[6..8].copy_from_slice(&size(&dataspace)?);
    out.extend_from_slice(&datatype);
    out.extend_from_slice(&dataspace);
    out.extend_from_slice(&body[data_at..]);
    Ok(Cow::Owned(out))
}

/// Read all attributes of the object whose header is at `header_address`.
///
/// They come in the order in which they were made where the file knows it, and
/// otherwise as the header has them or, from dense storage, by name.
///
/// An attribute whose own message cannot be decoded, for instance because of an
/// unknown datatype, is left out, so that it does not hide the others.
///
/// # Errors
///
/// When the object header or the dense storage is damaged.
pub fn read_attributes(file: &[u8], header_address: u64) -> Result<Vec<Attribute>, OxiH5Error> {
    let mut attributes = Vec::new();
    let mut info = None;
    for message in parse_messages(file, header_address)? {
        match message.msg_type {
            ATTRIBUTE => {
                let body = without_sharing(file, &message.data);
                if let Ok(attribute) = body.and_then(|b| parse_attribute(&b)) {
                    attributes.push((message.creation_order, attribute));
                }
            }
            ATTRIBUTE_INFO => info = Some(parse_attribute_info(&message.data)?),
            _ => {}
        }
    }

    // libhdf5 puts a new message where there is room, not at the end.
    attributes.sort_by_key(|(order, _)| *order);
    let mut attributes: Vec<Attribute> = attributes.into_iter().map(|(_, a)| a).collect();

    let Some((info, heap)) = info.and_then(|i| Some((i, i.heap_address?))) else {
        return Ok(attributes);
    };
    let index = info
        .name_index_address
        .or(info.creation_order_index_address)
        .ok_or_else(|| OxiH5Error::Format("attribute info: a heap without an index".into()))?;
    let heap = FractalHeap::parse(file, heap, 8)?;
    let mut dense = Vec::new();
    let mut records = shared::attribute_records(file, index)?;
    // In the order of the heap, so that it decodes no block twice.
    records.sort_by_cached_key(|(id, ..)| heap.parse_heap_id(id).map_or(0, |(at, _)| at));
    for (id, flags, order) in records {
        // The whole message can be in the heap for shared messages.
        let body = if flags & 2 != 0 {
            shared::in_heap(file, ATTRIBUTE, id)?
        } else {
            heap.object(id)?
        };
        let body = without_sharing(file, &body)?;
        if let Ok(attribute) = parse_attribute(&body) {
            let order = if info.creation_order_tracked {
                order
            } else {
                0
            };
            dense.push((order, attribute));
        }
    }
    dense.sort_by(|(a, x), (b, y)| (a, &x.name).cmp(&(b, &y.name)));
    attributes.extend(dense.into_iter().map(|(_, attribute)| attribute));
    Ok(attributes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribute_info_has_the_heap_first_and_the_optional_index_last() {
        let mut body = vec![0, 3, 9, 0];
        for address in [0x10u64, 0x20, 0x30] {
            body.extend_from_slice(&address.to_le_bytes());
        }
        let info = parse_attribute_info(&body).expect("info");
        assert!(info.creation_order_tracked);
        assert_eq!(info.heap_address, Some(0x10));
        assert_eq!(info.name_index_address, Some(0x20));
        assert_eq!(info.creation_order_index_address, Some(0x30));

        let mut body = vec![0, 0];
        body.extend_from_slice(&[0xFF; 16]);
        let info = parse_attribute_info(&body).expect("info");
        assert_eq!((info.heap_address, info.name_index_address), (None, None));
        assert!(parse_attribute_info(&body[..12]).is_err());
    }

    /// libhdf5 writes a header like this after deletions and insertions.
    #[test]
    fn attributes_in_a_header_come_in_creation_order() {
        let mut messages = Vec::new();
        for (name, order) in [(b"b\0", 1u16), (b"c\0", 2), (b"a\0", 0)] {
            // Version 3, sizes of name, datatype and dataspace, character set.
            let mut body = vec![3, 0, 2, 0, 12, 0, 4, 0, 0];
            body.extend_from_slice(name);
            body.extend_from_slice(&[0x10, 0, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0]); // u8
            body.extend_from_slice(&[2, 0, 0, 0]); // scalar
            body.push(order as u8);
            messages.extend_from_slice(&[0x0C, body.len() as u8, 0, 0]);
            messages.extend_from_slice(&order.to_le_bytes());
            messages.extend_from_slice(&body);
        }
        let mut file = b"OHDR\x02\x04".to_vec();
        file.push(messages.len() as u8);
        file.extend_from_slice(&messages);
        let checksum = crate::checksum::metadata_checksum(&file);
        file.extend_from_slice(&checksum.to_le_bytes());

        let read = read_attributes(&file, 0).expect("attributes");
        let names: Vec<&str> = read.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(read[2].data, [2]);
    }
}
