//! Messages that several objects share.
//!
//! An object header may hold, instead of a message, a note of where it is: in
//! another object's header (a committed datatype) or in the heap for shared
//! messages of the file.

use crate::btree_v2_walk::read_records;
use crate::fractal_heap::FractalHeap;
use crate::header::parse_raw_messages;
use crate::superblock::{self, read_u16_le, read_u32_le, read_u64_le};
use oxih5_core::OxiH5Error;

/// Bytes of one index in the shared message table.
const INDEX_LEN: usize = 30;

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("shared message: {what}"))
}

/// The body of the message of type `msg_type` that `note` stands for.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when the note or the place it names is damaged.
pub fn resolve(file: &[u8], msg_type: u16, note: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
    let (&version, &kind) = note
        .first()
        .zip(note.get(1))
        .ok_or_else(|| bad("empty note"))?;
    match (version, kind) {
        // version 1, kind 1, reserved 6, unused 8, address 8
        (1, _) => in_header(file, msg_type, read_u64_le(note, 16)?),
        (3, 1) => {
            let id = note.get(2..10).ok_or_else(|| bad("short heap ID"))?;
            in_heap(file, msg_type, id)
        }
        (2 | 3, _) => in_header(file, msg_type, read_u64_le(note, 2)?),
        _ => Err(bad(format!("unsupported version {version}"))),
    }
}

fn in_header(file: &[u8], msg_type: u16, address: u64) -> Result<Vec<u8>, OxiH5Error> {
    // The raw messages: one that is shared itself would lead in a circle.
    parse_raw_messages(file, address)?
        .into_iter()
        .find(|m| m.msg_type == msg_type && !m.is_shared())
        .map(|m| m.data)
        .ok_or_else(|| bad(format!("no message of type {msg_type:#x} at {address:#x}")))
}

/// Read a message from the file's heap for messages of its type.
pub(crate) fn in_heap(file: &[u8], msg_type: u16, id: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
    let sb = superblock::parse(file)?;
    let note = sb
        .superblock_extension_address
        .map(|address| parse_raw_messages(file, address))
        .transpose()?
        .and_then(|messages| messages.into_iter().find(|m| m.msg_type == 0x000F))
        .ok_or_else(|| bad("the file has no shared message table"))?;
    let table = read_u64_le(&note.data, 1)?;
    let count = usize::from(*note.data.get(9).ok_or_else(|| bad("short table message"))?);
    let bytes = usize::try_from(table)
        .ok()
        .and_then(|at| file.get(at..at.checked_add(4 + count * INDEX_LEN)?))
        .filter(|b| b.starts_with(b"SMTB"))
        .ok_or_else(|| bad(format!("no table at {table:#x}")))?;
    for index in bytes[4..].chunks_exact(INDEX_LEN) {
        // version 1, kind 1, message types 2, sizes and counts 10, index 8, heap 8
        let types = read_u16_le(index, 2)?;
        if msg_type < 16 && types & (1 << msg_type) != 0 {
            return FractalHeap::parse(file, read_u64_le(index, 22)?, 8)?.object(id);
        }
    }
    Err(bad(format!("no index for messages of type {msg_type:#x}")))
}

/// An entry of a dense attribute index: heap ID, message flags, creation order.
pub(crate) type AttributeRecord<'a> = (&'a [u8], u8, u32);

/// The entries of the dense attribute index at `index`.
pub(crate) fn attribute_records(
    file: &[u8],
    index: u64,
) -> Result<Vec<AttributeRecord<'_>>, OxiH5Error> {
    let tree = read_records(file, index)?;
    // Type 8 has a name hash after these fields, type 9 has not.
    let expected = match tree.kind {
        8 => 17,
        9 => 13,
        kind => return Err(bad(format!("attribute index of type {kind}"))),
    };
    if tree.record_size != expected {
        return Err(bad(format!(
            "attribute index with records of {} bytes",
            tree.record_size
        )));
    }
    tree.records
        .iter()
        .map(|r| Ok((&r[..8], r[8], read_u32_le(r, 9)?)))
        .collect()
}
