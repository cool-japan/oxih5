//! Rewriting an object header in place.
//!
//! A header keeps its address, because everything that refers to the object
//! does so by it, and its first block keeps its size. Messages that no longer
//! fit go to a new continuation block at the end of the file, which is made
//! larger than needed so that not every added message takes another one.

use std::collections::HashSet;

use super::changes::Changes;
use oxih5_core::OxiH5Error;

const NIL: u16 = 0x0000;
const CONTINUATION: u16 = 0x0010;
const REFERENCE_COUNT: u16 = 0x0016;
/// Data of a continuation message: address and length of the block.
const CONTINUATION_LEN: usize = 16;
/// The largest message data the 16-bit size field allows; a version-1 message
/// is padded to a multiple of eight.
const MAX_DATA: usize = 65_528;
const MAX_BLOCKS: usize = 4096;

/// One message as the header stores it: a shared one is not resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct HeaderMessage {
    /// What the message is.
    pub kind: u16,
    /// Message flags.
    pub flags: u8,
    /// Position in the order of creation, which only headers that track the
    /// order of their attributes store.
    pub order: u16,
    /// The message itself, in a version-1 header with its padding.
    pub data: Vec<u8>,
}

/// Room for messages: `len` bytes at `address`. The block around it starts at
/// `block`, and in a version-2 header has a checksum after the room.
#[derive(Debug, Clone, Copy)]
struct Room {
    block: u64,
    address: u64,
    len: usize,
}

/// An object header with its messages, continuation blocks included.
#[derive(Debug, Clone)]
pub struct ObjectHeader {
    address: u64,
    version: u8,
    /// Bytes of a message before its data.
    prefix: usize,
    rooms: Vec<Room>,
    /// Flags of a version-2 header.
    flags: u8,
    max_compact: Option<u16>,
    /// The messages, without continuations and unused space.
    pub messages: Vec<HeaderMessage>,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("object header: {what}"))
}

fn uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | u64::from(b))
}

impl ObjectHeader {
    /// Read the header at `address`.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the header is damaged.
    pub fn read(changes: &Changes<'_>, address: u64) -> Result<Self, OxiH5Error> {
        let start = changes.read(address, 16)?;
        let mut header = if &start[..4] == b"OHDR" {
            if start[4] != 2 {
                return Err(OxiH5Error::UnsupportedHeader(start[4]));
            }
            let flags = start[5];
            let mut at = address + 6;
            if flags & 0x20 != 0 {
                at += 16;
            }
            let mut max_compact = None;
            if flags & 0x10 != 0 {
                max_compact = Some(uint(&changes.read(at, 2)?) as u16);
                at += 4;
            }
            let width = 1usize << (flags & 3);
            let len = uint(&changes.read(at, width)?);
            let room = Room {
                block: address,
                address: at + width as u64,
                len: usize::try_from(len).map_err(|_| bad("too large"))?,
            };
            Self {
                address,
                version: 2,
                prefix: if flags & 0x04 != 0 { 6 } else { 4 },
                rooms: vec![room],
                flags,
                max_compact,
                messages: Vec::new(),
            }
        } else if start[0] == 1 {
            let room = Room {
                block: address,
                address: address + 16,
                len: uint(&start[8..12]) as usize,
            };
            Self {
                address,
                version: 1,
                prefix: 8,
                rooms: vec![room],
                flags: 0,
                max_compact: None,
                messages: Vec::new(),
            }
        } else {
            return Err(OxiH5Error::UnsupportedHeader(start[0]));
        };

        let mut seen = HashSet::from([address]);
        let mut next = 0;
        while let Some(&room) = header.rooms.get(next) {
            next += 1;
            for (block, len) in header.read_room(changes, room)? {
                if !seen.insert(block) || header.rooms.len() >= MAX_BLOCKS {
                    return Err(bad("the continuation blocks form a cycle"));
                }
                let len = usize::try_from(len).map_err(|_| bad("too large"))?;
                header.rooms.push(header.continuation(changes, block, len)?);
            }
        }
        Ok(header)
    }

    /// The room in the continuation block of `len` bytes at `block`.
    fn continuation(
        &self,
        changes: &Changes<'_>,
        block: u64,
        len: usize,
    ) -> Result<Room, OxiH5Error> {
        if self.version == 1 {
            return Ok(Room {
                block,
                address: block,
                len,
            });
        }
        if changes.read(block, 4)? != b"OCHK" {
            return Err(bad(format!("no continuation block at {block:#x}")));
        }
        Ok(Room {
            block,
            address: block + 4,
            len: len.checked_sub(8).ok_or_else(|| bad("block too short"))?,
        })
    }

    /// Read the messages in `room` and return the continuations among them.
    fn read_room(
        &mut self,
        changes: &Changes<'_>,
        room: Room,
    ) -> Result<Vec<(u64, u64)>, OxiH5Error> {
        let bytes = changes.read(room.address, room.len)?;
        let mut continuations = Vec::new();
        let mut at = 0;
        while at + self.prefix <= bytes.len() {
            let head = &bytes[at..at + self.prefix];
            let (kind, len, flags, order) = if self.version == 1 {
                (uint(&head[..2]), uint(&head[2..4]), head[4], 0)
            } else {
                let order = if self.prefix == 6 {
                    uint(&head[4..])
                } else {
                    0
                };
                (u64::from(head[0]), uint(&head[1..3]), head[3], order)
            };
            at += self.prefix;
            let data = bytes
                .get(at..at + len as usize)
                .ok_or_else(|| bad("a message is longer than its block"))?;
            at += len as usize;
            if self.version == 1 {
                at = at.next_multiple_of(8);
            }
            match kind as u16 {
                NIL => {}
                CONTINUATION if data.len() >= CONTINUATION_LEN => {
                    continuations.push((uint(&data[..8]), uint(&data[8..16])));
                }
                CONTINUATION => return Err(bad("continuation too short")),
                kind => self.messages.push(HeaderMessage {
                    kind,
                    flags,
                    order: order as u16,
                    data: data.to_vec(),
                }),
            }
        }
        Ok(continuations)
    }

    /// 1 or 2.
    pub fn version(&self) -> u8 {
        self.version
    }

    /// Whether messages store their position in the order of creation.
    pub fn tracks_order(&self) -> bool {
        self.prefix == 6
    }

    /// Whether attributes in dense storage have an index by order of creation.
    pub(super) fn indexes_order(&self) -> bool {
        self.flags & 0x08 != 0
    }

    /// How many attributes the header holds before they go to dense storage,
    /// when it is not the default.
    pub(super) fn max_compact_attributes(&self) -> Option<u16> {
        self.max_compact
    }

    /// The first message of a kind.
    pub fn message(&self, kind: u16) -> Option<&HeaderMessage> {
        self.messages.iter().find(|m| m.kind == kind)
    }

    /// The data of the first message of a kind, to change it.
    ///
    /// # Errors
    ///
    /// When there is none, or it is shared with other objects.
    pub fn own_message(&self, kind: u16) -> Result<&[u8], OxiH5Error> {
        let message = self
            .message(kind)
            .ok_or_else(|| bad(format!("no message of type {kind:#06x}")))?;
        if message.flags & 0x02 != 0 {
            return Err(OxiH5Error::NotImplemented(format!(
                "changing a message of type {kind:#06x} that other objects share"
            )));
        }
        Ok(&message.data)
    }

    /// Replace the data of the first message of a kind.
    ///
    /// # Errors
    ///
    /// When there is none, or it is shared with other objects.
    pub fn replace(&mut self, kind: u16, data: Vec<u8>) -> Result<(), OxiH5Error> {
        self.own_message(kind)?;
        if let Some(message) = self.messages.iter_mut().find(|m| m.kind == kind) {
            message.data = data;
        }
        Ok(())
    }

    /// Add to the number of hard links that lead to the object.
    ///
    /// # Errors
    ///
    /// When the header is damaged or the count overflows.
    pub fn add_references(&mut self, changes: &mut Changes<'_>, n: u32) -> Result<(), OxiH5Error> {
        let more = |count: u64| {
            u32::try_from(count + u64::from(n)).map_err(|_| bad("too many links to an object"))
        };
        if self.version == 1 {
            let count = more(uint(&changes.read(self.address + 4, 4)?))?;
            return changes.write(self.address + 4, &count.to_le_bytes());
        }
        let place = self.messages.iter().position(|m| m.kind == REFERENCE_COUNT);
        let count = match place.map(|i| self.messages[i].data.get(1..5)) {
            None => 1,
            Some(Some(count)) => uint(count),
            Some(None) => return Err(bad("reference count too short")),
        };
        let mut data = vec![0];
        data.extend_from_slice(&more(count)?.to_le_bytes());
        match place {
            Some(i) => self.messages[i].data = data,
            None => self.messages.push(HeaderMessage {
                kind: REFERENCE_COUNT,
                flags: 0,
                order: 0,
                data,
            }),
        }
        Ok(())
    }

    /// Bytes a message takes, data and all.
    fn space(&self, message: &HeaderMessage) -> usize {
        let len = message.data.len();
        self.prefix
            + if self.version == 1 {
                len.next_multiple_of(8)
            } else {
                len
            }
    }

    fn put(&self, out: &mut Vec<u8>, message: &HeaderMessage) {
        let len = self.space(message) - self.prefix;
        if self.version == 1 {
            out.extend_from_slice(&message.kind.to_le_bytes());
            out.extend_from_slice(&(len as u16).to_le_bytes());
            out.extend_from_slice(&[message.flags, 0, 0, 0]);
        } else {
            out.push(message.kind as u8);
            out.extend_from_slice(&(len as u16).to_le_bytes());
            out.push(message.flags);
            if self.prefix == 6 {
                out.extend_from_slice(&message.order.to_le_bytes());
            }
        }
        let end = out.len() + len;
        out.extend_from_slice(&message.data);
        out.resize(end, 0);
    }

    /// Fill `out` up to `len` with unused space; returns the number of messages
    /// that takes.
    fn fill(&self, out: &mut Vec<u8>, len: usize) -> usize {
        let mut count = 0;
        while out.len() + self.prefix <= len {
            let data = (len - out.len() - self.prefix).min(MAX_DATA);
            self.put(
                out,
                &HeaderMessage {
                    kind: NIL,
                    flags: 0,
                    order: 0,
                    data: vec![0; data],
                },
            );
            count += 1;
        }
        // What is left in a version-2 block is too short for a message.
        out.resize(len, 0);
        count
    }

    /// Write the messages back.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when a message exceeds 64 KiB, or the header has
    /// no room for the 24 bytes that refer to a continuation block.
    pub fn write(&mut self, changes: &mut Changes<'_>) -> Result<(), OxiH5Error> {
        if let Some(m) = self.messages.iter().find(|m| m.data.len() > MAX_DATA) {
            return Err(bad(format!(
                "a message of type {:#06x} has {} bytes, over the limit of {MAX_DATA}",
                m.kind,
                m.data.len()
            )));
        }
        let link = self.prefix + CONTINUATION_LEN;
        let mut left: &[HeaderMessage] = &self.messages;
        let mut filled: Vec<(Room, Vec<u8>)> = Vec::new();
        let mut count = 0;
        let mut rooms = self.rooms.iter().copied();
        loop {
            let needed: usize = left.iter().map(|m| self.space(m)).sum();
            let room = match rooms.next() {
                Some(room) => room,
                None if left.is_empty() => break,
                None => {
                    // With some room for messages to come.
                    let len = (needed + (needed / 2).clamp(64, 4096)).next_multiple_of(8);
                    let around = if self.version == 1 { 0 } else { 8 };
                    let block = changes.allocate(len + around)?;
                    if self.version == 2 {
                        changes.write(block, b"OCHK")?;
                    }
                    Room {
                        block,
                        address: block + around as u64 / 2,
                        len,
                    }
                }
            };
            // All blocks stay linked, each from the one before.
            let last = filled.len() + 1 >= self.rooms.len();
            let mut space = room.len;
            if !(last && needed <= space) {
                space = space.checked_sub(link).ok_or_else(|| {
                    OxiH5Error::NotImplemented(
                        "object header without room for a continuation message".into(),
                    )
                })?;
            }
            let mut out = Vec::with_capacity(room.len);
            while let Some((message, rest)) = left.split_first() {
                if out.len() + self.space(message) > space {
                    break;
                }
                self.put(&mut out, message);
                count += 1;
                left = rest;
            }
            filled.push((room, out));
        }

        let around = if self.version == 1 { 0 } else { 8 };
        let next: Vec<Option<Room>> = (1..=filled.len())
            .map(|i| filled.get(i).map(|(room, _)| *room))
            .collect();
        for ((room, mut out), next) in filled.iter().cloned().zip(next) {
            if let Some(next) = next {
                let mut data = next.block.to_le_bytes().to_vec();
                data.extend_from_slice(&((next.len + around) as u64).to_le_bytes());
                let message = HeaderMessage {
                    kind: CONTINUATION,
                    flags: 0,
                    order: 0,
                    data,
                };
                self.put(&mut out, &message);
                count += 1;
            }
            count += self.fill(&mut out, room.len);
            changes.write(room.address, &out)?;
            if self.version == 2 {
                let end = room.address + room.len as u64 + 4;
                changes.seal(room.block, (end - room.block) as usize);
            }
        }
        if self.version == 1 {
            let count = u16::try_from(count).map_err(|_| bad("too many messages"))?;
            changes.write(self.address + 2, &count.to_le_bytes())?;
        }
        self.rooms = filled.into_iter().map(|(room, _)| room).collect();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::parse_raw_messages;

    fn message(kind: u16, len: usize) -> HeaderMessage {
        HeaderMessage {
            kind,
            flags: 0,
            order: kind,
            data: vec![kind as u8; len],
        }
    }

    /// Grow a header step by step; both readers must agree with what was put in.
    fn grow(file: Vec<u8>) {
        let mut file = file;
        let mut expected: Vec<HeaderMessage> = Vec::new();
        for step in 1..40u16 {
            let mut changes = Changes::new(&file, file.len() as u64);
            let mut header = ObjectHeader::read(&changes, 0).expect("read");
            assert_eq!(header.messages, expected, "step {step}");
            header
                .messages
                .push(message(0x20 + step, usize::from(step % 7) * 40));
            if !header.tracks_order() {
                for m in &mut header.messages {
                    m.order = 0;
                }
            }
            header.write(&mut changes).expect("write");
            expected.clone_from(&header.messages);
            let done = changes.finish().expect("finish");
            for (at, bytes) in &done.overwritten {
                let at = *at as usize;
                file[at..at + bytes.len()].copy_from_slice(bytes);
            }
            file.resize(done.start as usize, 0);
            file.extend_from_slice(&done.new_blocks());
        }
        let read = parse_raw_messages(&file, 0).expect("parse");
        assert_eq!(read.len(), expected.len());
        for (r, e) in read.iter().zip(&expected) {
            assert_eq!((r.msg_type, &r.data), (e.kind, &e.data));
        }
        assert!(file.len() < 16_000, "{} bytes", file.len());
    }

    #[test]
    fn version_1_headers_grow() {
        let mut file = vec![1, 0, 1, 0, 1, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0];
        file.extend_from_slice(&[0, 0, 56, 0, 0, 0, 0, 0]);
        file.resize(80, 0);
        grow(file);
    }

    #[test]
    fn version_2_headers_grow_with_and_without_order() {
        for flags in [0u8, 4] {
            let mut file = b"OHDR".to_vec();
            file.extend_from_slice(&[2, flags, 50]);
            file.resize(7 + 50 + 4, 0);
            grow(file);
        }
    }

    #[test]
    fn a_header_without_room_is_refused() {
        let mut file = b"OHDR".to_vec();
        file.extend_from_slice(&[2, 0, 10]);
        file.resize(21, 0);
        let mut changes = Changes::new(&file, 24);
        let mut header = ObjectHeader::read(&changes, 0).expect("read");
        header.messages.push(message(3, 40));
        let err = header.write(&mut changes).expect_err("no room");
        assert!(matches!(err, OxiH5Error::NotImplemented(_)), "{err}");
    }
}
