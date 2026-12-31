//! Version-2 object headers ("OHDR"), for objects whose attributes need one.
//!
//! ```text
//! signature "OHDR", version = 2, flags
//!     bits 0-1  width of the size field: 1, 2, 4 or 8 bytes
//!     bit 2     creation order of attributes tracked
//!     bit 3     creation order of attributes indexed
//! size of the messages
//! messages
//!     type 1, size 2, flags 1, creation order 2 (with bit 2), body
//! checksum
//! ```
//!
//! Unlike in version 1 nothing is padded. All messages are in one chunk; its
//! size field is wide enough for any header, so no continuation is needed.
//!
//! After the messages of the object come two of this module: Attribute Info
//! (0x0015), and Reference Count (0x0016), which version 1 has in its prefix.
//! The count is known only after the layout pass, and libhdf5 writes the
//! message for counts above one, so its place is reserved and holds an empty
//! NIL message (0x0000) otherwise.

use super::image::Buf;
use oxih5_core::OxiH5Error;

use super::attr_storage::AttrHeader;
use super::checksum::metadata_checksum;
use super::oh::{OhAddrs, OhMsg};
use super::{check_size, narrow};

const FLAG_ORDER_TRACKED: u8 = 0x04;
const FLAG_ORDER_INDEXED: u8 = 0x08;

/// Message flag of Attribute Info and Reference Count: never shared.
const MSG_FLAG_DONT_SHARE: u8 = 0x04;

const MSG_NIL: u16 = 0x0000;
const MSG_ATTRIBUTE: u16 = 0x000C;
const MSG_ATTRIBUTE_INFO: u16 = 0x0015;
const MSG_REFERENCE_COUNT: u16 = 0x0016;

/// Version and count.
const REFERENCE_COUNT_BODY: usize = 5;

impl AttrHeader {
    /// Bytes before a message's body.
    fn message_prefix(&self) -> usize {
        4 + if self.order_tracked { 2 } else { 0 }
    }

    /// Body of the Attribute Info message.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if there are too many attributes.
    fn info_body(&self) -> Result<Vec<u8>, OxiH5Error> {
        let mut body = vec![
            0, // version
            u8::from(self.order_tracked) | u8::from(self.order_indexed) << 1,
        ];
        if self.order_tracked {
            let next: u16 = narrow("attribute creation order", self.count)?;
            body.extend_from_slice(&next.to_le_bytes());
        }
        let addrs = self.addrs();
        body.extend_from_slice(&addrs.heap.to_le_bytes());
        body.extend_from_slice(&addrs.name_index.to_le_bytes());
        if self.order_indexed {
            body.extend_from_slice(&addrs.order_index.to_le_bytes());
        }
        Ok(body)
    }
}

/// Bytes of all messages.
fn messages_size(msgs: &[OhMsg<'_>], header: &AttrHeader) -> Result<usize, OxiH5Error> {
    let prefix = header.message_prefix();
    let mut size = prefix + header.info_body()?.len() + prefix + REFERENCE_COUNT_BODY;
    for msg in msgs {
        size += prefix + msg.body_size()?;
    }
    Ok(size)
}

/// Width of the size field and the flag bits that declare it.
fn size_width(size: usize) -> (usize, u8) {
    match size {
        0..=0xFF => (1, 0),
        0x100..=0xFFFF => (2, 1),
        0x1_0000..=0xFFFF_FFFF => (4, 2),
        _ => (8, 3),
    }
}

/// Size of the header holding `msgs` and what [`AttrHeader`] adds.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if a message cannot be sized.
pub(super) fn oh_size(msgs: &[OhMsg<'_>], header: &AttrHeader) -> Result<usize, OxiH5Error> {
    let size = messages_size(msgs, header)?;
    Ok(6 + size_width(size).0 + size + 4)
}

/// Write the header at `addr`; returns bytes written.
///
/// Attribute messages take their creation order from their position among them.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if a message body exceeds its 16-bit size field
/// or differs in length from what was reserved.
pub(super) fn write_oh(
    buf: &mut dyn Buf,
    addr: usize,
    msgs: &[OhMsg<'_>],
    addrs: &OhAddrs,
    refcount: u32,
    header: &AttrHeader,
) -> Result<usize, OxiH5Error> {
    let total = oh_size(msgs, header)?;
    let size = messages_size(msgs, header)?;
    let (width, mut flags) = size_width(size);
    if header.order_tracked {
        flags |= FLAG_ORDER_TRACKED;
    }
    if header.order_indexed {
        flags |= FLAG_ORDER_INDEXED;
    }
    buf[addr..addr + 4].copy_from_slice(b"OHDR");
    buf[addr + 4] = 2;
    buf[addr + 5] = flags;
    let mut at = addr + 6;
    buf[at..at + width].copy_from_slice(&(size as u64).to_le_bytes()[..width]);
    at += width;

    // Write a message's prefix; returns where its body starts.
    let prefix = |buf: &mut dyn Buf, at: usize, kind: u16, len: usize, flags: u8, order: u16| {
        let len: u16 = narrow("object header message size", len)?;
        buf[at] = kind as u8; // all types are below 0x100
        buf[at + 1..at + 3].copy_from_slice(&len.to_le_bytes());
        buf[at + 3] = flags;
        if header.order_tracked {
            buf[at + 4..at + 6].copy_from_slice(&order.to_le_bytes());
        }
        Ok::<usize, OxiH5Error>(at + header.message_prefix())
    };

    let mut next_order = 0u16;
    for msg in msgs {
        let len = msg.body_size()?;
        let kind = msg.msg_type();
        let order = if kind == MSG_ATTRIBUTE {
            next_order = next_order.saturating_add(1);
            next_order - 1
        } else {
            0
        };
        at = prefix(buf, at, kind, len, msg.flags(), order)?;
        check_size(msg.what(), msg.write_body(buf, at, addrs)?, len)?;
        at += len;
    }

    let info = header.info_body()?;
    at = prefix(
        buf,
        at,
        MSG_ATTRIBUTE_INFO,
        info.len(),
        MSG_FLAG_DONT_SHARE,
        0,
    )?;
    buf[at..at + info.len()].copy_from_slice(&info);
    at += info.len();

    let (kind, flags, count) = if refcount > 1 {
        (MSG_REFERENCE_COUNT, MSG_FLAG_DONT_SHARE, refcount)
    } else {
        (MSG_NIL, 0, 0)
    };
    at = prefix(buf, at, kind, REFERENCE_COUNT_BODY, flags, 0)?;
    buf[at] = 0; // version
    buf[at + 1..at + 5].copy_from_slice(&count.to_le_bytes());
    at += REFERENCE_COUNT_BODY;

    let checksum = metadata_checksum(&buf[addr..at]);
    buf[at..at + 4].copy_from_slice(&checksum.to_le_bytes());
    check_size("version 2 object header", at + 4 - addr, total)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::super::attr_storage::AttrStorage;
    use super::super::elem::{ResolvedAttr, ResolvedAttrKind};
    use super::*;

    fn written(options: AttrStorage, refcount: u32) -> Vec<u8> {
        let attrs: Vec<ResolvedAttr<'_>> = ["a", "b"]
            .into_iter()
            .map(|name| ResolvedAttr {
                name,
                kind: ResolvedAttrKind::I64(7),
            })
            .collect();
        let header = AttrHeader::plan(options, &attrs, 1)
            .expect("plan")
            .expect("version 2");
        let mut msgs = vec![OhMsg::SymbolTable];
        msgs.extend(attrs.iter().map(OhMsg::Attr));
        let mut buf = vec![0xAAu8; oh_size(&msgs, &header).expect("size")];
        let addrs = OhAddrs {
            btree: 0x11,
            heap: 0x22,
            ..OhAddrs::default()
        };
        write_oh(&mut buf, 0, &msgs, &addrs, refcount, &header).expect("write");
        buf
    }

    /// The Attribute Info body and flags, the orders beside the messages and
    /// the header flags 0b1100 are what libhdf5 2.0.0 writes for an object with
    /// `track_order=True`; so is the Reference Count message of an alias.
    #[test]
    fn a_header_with_tracked_attributes_matches_libhdf5() {
        let options = AttrStorage {
            order_tracked: true,
            order_indexed: true,
            ..AttrStorage::default()
        };
        let buf = written(options, 2);
        assert_eq!(&buf[..6], b"OHDR\x02\x0C");
        assert_eq!(usize::from(buf[6]) + 7 + 4, buf.len());
        assert_eq!(buf[7..13], [0x11, 16, 0, 0, 0, 0]);
        let first = 13 + 16;
        assert_eq!(buf[first..first + 6], [0x0C, 48, 0, 0, 0, 0]);
        let second = first + 6 + 48;
        assert_eq!(buf[second..second + 6], [0x0C, 48, 0, 0, 1, 0]);
        let info = second + 6 + 48;
        assert_eq!(
            buf[info..info + 10],
            [0x15, 28, 0, 4, 0, 0, 0, 3, 2, 0],
            "flags 4, tracked and indexed, next order 2"
        );
        assert!(buf[info + 10..info + 34].iter().all(|&b| b == 0xFF));
        assert_eq!(
            buf[info + 34..info + 45],
            [0x16, 5, 0, 4, 0, 0, 0, 2, 0, 0, 0]
        );
        let end = buf.len() - 4;
        assert_eq!(info + 45, end);
        assert_eq!(buf[end..], metadata_checksum(&buf[..end]).to_le_bytes());
    }

    #[test]
    fn a_single_reference_leaves_a_nil_message() {
        let options = AttrStorage {
            dense: true,
            ..AttrStorage::default()
        };
        let buf = written(options, 1);
        let end = buf.len() - 4;
        assert_eq!(buf[5], 0, "no order, sizes of one byte");
        assert_eq!(buf[end - 9..end], [0, 5, 0, 0, 0, 0, 0, 0, 0]);
    }
}
