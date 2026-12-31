//! How an object stores its attributes, where that is not the default.
//!
//! By default attributes are messages in a version-1 object header. That header
//! cannot hold a message over 64 KiB or refer to dense storage, and it does not
//! know the order in which attributes were made. An object that needs one of
//! these gets a version-2 header with an Attribute Info message (see
//! [`super::oh_v2`]), as libhdf5 does, and [`AttrHeader`] describes it.
//!
//! Everything here asks an attribute only for its name and its message bytes,
//! never for its kind.

use super::image::Buf;
use oxih5_core::OxiH5Error;

use super::dense::{fits_header_message, DenseAddrs, DenseEntry, DenseStorage};
use super::elem::ResolvedAttr;
use super::oh::{self, OhAddrs, OhMsg};
use super::tree::{dataset_mut, group_mut, split_path, GroupNode};
use super::{check_size, oh_v2, pad8};

/// Most attributes an object keeps in its header; libhdf5's default.
const MAX_COMPACT_ATTRIBUTES: usize = 8;

/// Most attributes an object can have that tracks their order: the order is a
/// 16-bit number.
pub(super) const MAX_TRACKED_ATTRIBUTES: usize = u16::MAX as usize;

/// Creation order of an attribute whose object does not track it.
const UNTRACKED_ORDER: u64 = 0xFFFF;

/// What the caller asked for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct AttrStorage {
    /// Put the attributes into dense storage, however few they are.
    pub(crate) dense: bool,
    /// Record the order in which the attributes were made.
    pub(crate) order_tracked: bool,
    /// Index dense attributes by that order; implies `order_tracked`.
    pub(crate) order_indexed: bool,
}

/// The attribute part of a version-2 object header.
pub(super) struct AttrHeader {
    pub(super) order_tracked: bool,
    pub(super) order_indexed: bool,
    /// Number of attributes, and the next creation order.
    pub(super) count: usize,
    /// Set when the attributes are not in the header.
    dense: Option<DenseStorage>,
}

impl AttrHeader {
    /// Decide on the header of an object with `attrs` and `other_messages`
    /// more messages; `None` is a version-1 header.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if there are more attributes than the
    /// format can number, or more than their heap can address.
    pub(super) fn plan(
        options: AttrStorage,
        attrs: &[ResolvedAttr<'_>],
        other_messages: usize,
    ) -> Result<Option<Self>, OxiH5Error> {
        let order_tracked = options.order_tracked || options.order_indexed;
        let dense = !attrs.is_empty()
            && (options.dense
                || (order_tracked && attrs.len() > MAX_COMPACT_ATTRIBUTES)
                || attrs.len() + other_messages > usize::from(u16::MAX)
                || attrs.iter().any(|a| !fits_header_message(a.body_size())));
        if !dense && !order_tracked {
            return Ok(None);
        }
        if order_tracked && attrs.len() > MAX_TRACKED_ATTRIBUTES {
            return Err(too_many_tracked());
        }
        let dense = if dense {
            let entries: Vec<DenseEntry<'_>> = attrs
                .iter()
                .enumerate()
                .map(|(i, attr)| DenseEntry {
                    name: attr.name,
                    size: attr.body_size(),
                    creation_order: if order_tracked {
                        i as u64
                    } else {
                        UNTRACKED_ORDER
                    },
                })
                .collect();
            Some(DenseStorage::attributes(&entries, options.order_indexed)?)
        } else {
            None
        };
        Ok(Some(Self {
            order_tracked,
            order_indexed: options.order_indexed,
            count: attrs.len(),
            dense,
        }))
    }

    /// Where the dense attributes are; undefined when they are in the header.
    pub(super) fn addrs(&self) -> DenseAddrs {
        self.dense
            .as_ref()
            .map_or_else(DenseAddrs::default, DenseStorage::addrs)
    }
}

/// The attributes that are messages of the object header.
pub(super) fn header_attrs<'s, 'a>(
    header: Option<&AttrHeader>,
    attrs: &'s [ResolvedAttr<'a>],
) -> &'s [ResolvedAttr<'a>] {
    match header {
        Some(AttrHeader { dense: Some(_), .. }) => &[],
        _ => attrs,
    }
}

/// Bytes to reserve for the object header with `msgs`.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if a message cannot be sized.
pub(super) fn header_size(
    header: Option<&AttrHeader>,
    msgs: &[OhMsg<'_>],
) -> Result<usize, OxiH5Error> {
    match header {
        Some(header) => Ok(pad8(oh_v2::oh_size(msgs, header)?)),
        None => oh::oh_size(msgs),
    }
}

/// Place the dense attributes, if any, at `current` and move it past them.
pub(super) fn assign(header: &mut Option<AttrHeader>, current: &mut usize) {
    if let Some(dense) = header.as_mut().and_then(|h| h.dense.as_mut()) {
        dense.assign(current);
    }
}

/// Emit an object header and its dense attributes, if any; returns the bytes
/// written for the header.
///
/// `attrs` must have their final values: checksums cover them.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if a message cannot be encoded or differs in
/// length from what was planned.
pub(super) fn write_header(
    header: Option<&AttrHeader>,
    buf: &mut dyn Buf,
    addr: usize,
    msgs: &[OhMsg<'_>],
    addrs: &OhAddrs,
    refcount: u32,
    attrs: &[ResolvedAttr<'_>],
) -> Result<usize, OxiH5Error> {
    let Some(header) = header else {
        return oh::write_oh(buf, addr, msgs, addrs, refcount);
    };
    let wrote = oh_v2::write_oh(buf, addr, msgs, addrs, refcount, header)?;
    if let Some(dense) = &header.dense {
        let mut objects = Vec::with_capacity(attrs.len());
        for attr in attrs {
            let mut bytes = vec![0u8; attr.body_size()];
            let len = attr.write_body(&mut bytes, 0)?;
            check_size("dense attribute", len, bytes.len())?;
            objects.push(bytes);
        }
        dense.write(buf, "dense attributes", &objects)?;
    }
    Ok(pad8(wrote))
}

pub(super) fn too_many_tracked() -> OxiH5Error {
    OxiH5Error::Format(format!(
        "an object that tracks the creation order of its attributes holds at most \
         {MAX_TRACKED_ATTRIBUTES} of them"
    ))
}

/// The attribute storage options of the group or dataset at `path`.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if `path` is malformed and
/// `OxiH5Error::NotFound` if it names no dataset or group.
pub(super) fn options_mut<'a>(
    root: &'a mut GroupNode,
    path: &str,
) -> Result<&'a mut AttrStorage, OxiH5Error> {
    let segments = split_path(path)?;
    let Some((&name, parents)) = segments.split_last() else {
        return Ok(&mut root.attr_storage);
    };
    if dataset_mut(root, path).is_ok() {
        let parent = group_mut(root, parents, false)?;
        return Ok(parent
            .dataset_attr_storage
            .entry(name.to_string())
            .or_default());
    }
    Ok(&mut group_mut(root, &segments, false)?.attr_storage)
}
