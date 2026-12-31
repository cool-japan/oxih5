//! File addresses inside element data.
//!
//! References and variable-length values are stored as addresses, and those are
//! known only once the file is laid out.  Element data that holds any is
//! therefore kept as plain bytes with zeros in those places, together with a
//! list of [`Patch`]es saying what goes where; the global heap objects the
//! values bring along ([`ValueRefs::heap`]) are kept the same way, since a
//! sequence can hold references and further sequences.
//!
//! Lengths never depend on addresses.  The build path uses this order:
//!
//! 1. lay out all objects, which settles every object header address;
//! 2. [`PlannedRefs::register`]: fill in the object addresses and hand the heap
//!    objects to the file's [`GlobalHeapWriter`], with zeros for heap IDs;
//! 3. [`GlobalHeapWriter::layout`]: settle where every heap object will be;
//! 4. [`PlannedRefs::place`]: fill in the heap IDs inside heap objects, and
//!    keep the finished patches of the element data;
//! 5. [`PlannedRefs::apply`]: put those into any copy of the element data.

use std::borrow::Cow;
use std::collections::HashMap;

use oxih5_core::OxiH5Error;
use oxih5_format::values::RegionSelection;
use oxih5_format::{GlobalHeapWriter, HeapObjectLocation};

use super::elem::{ResolvedAttr, ResolvedAttrKind};
use super::plan::{join, Base, GroupPlan};
use super::selection;
use super::tree::LinkKind;

/// What belongs at one place of some element data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PatchTarget {
    /// The 8-byte object header address of the object at this path, which has
    /// no leading `/`.
    ObjectAddress(String),
    /// The 12-byte global heap ID (collection address, object index) of the
    /// object at this index of [`ValueRefs::heap`].
    HeapId(usize),
}

/// One place that has to be filled in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Patch {
    /// Byte position within the data the patch belongs to.
    pub(crate) pos: usize,
    /// What goes there.
    pub(crate) target: PatchTarget,
}

/// Bytes with the places still to fill in.
#[derive(Debug, Default)]
pub(crate) struct PatchedBytes {
    /// The bytes, zero where a patch goes.
    pub(crate) bytes: Vec<u8>,
    /// The patches, in ascending position.
    pub(crate) patches: Vec<Patch>,
}

/// One global heap object that belongs to some element data.
#[derive(Debug)]
pub(crate) enum HeapObject {
    /// The elements of a sequence, or the characters of a string.
    Data(PatchedBytes),
    /// What a region reference points to.  It stays a description until the
    /// dataset is laid out, because its shape decides how to read a hyperslab.
    Region {
        /// Path of the dataset, without a leading `/`.
        dataset: String,
        /// The selected elements.
        selection: RegionSelection,
    },
}

/// The addresses in the element data of one dataset or attribute.
///
/// Empty for data that holds none.
#[derive(Debug, Default)]
pub(crate) struct ValueRefs {
    /// Places in the element data itself.
    pub(crate) patches: Vec<Patch>,
    /// The heap objects that [`PatchTarget::HeapId`] counts, in the element
    /// data and in these objects alike.
    pub(crate) heap: Vec<HeapObject>,
}

/// An object that a reference can point to.
#[derive(Debug, Clone)]
pub(super) struct RefTarget<'a> {
    /// Address of its object header.
    addr: u64,
    /// The shape, for a dataset.
    shape: Option<Cow<'a, [usize]>>,
}

/// Every object of the file by its path.
pub(super) struct RefTargets<'a> {
    /// The objects, by the path they were created at.
    objects: HashMap<String, RefTarget<'a>>,
    /// The path of the object each hard alias names, by the alias's own path.
    aliases: HashMap<String, &'a str>,
    /// What the file had before.
    base: &'a Base<'a>,
}

impl<'a> RefTargets<'a> {
    /// Look an object up by path, following hard aliases along the way.
    fn find(&self, path: &str) -> Result<RefTarget<'a>, String> {
        let mut at = String::new();
        for name in path.split('/').filter(|name| !name.is_empty()) {
            at = join(&at, name);
            // An alias names an object, never another alias.
            if let Some(target) = self.aliases.get(&at) {
                at = (*target).to_string();
            }
        }
        let known = self.objects.get(&at).cloned().or_else(|| {
            let object = self.base.find(&at)?;
            Some(RefTarget {
                addr: object.address,
                shape: object.shape.map(Cow::Owned),
            })
        });
        known.ok_or_else(|| {
            format!("reference target '/{path}' names no dataset or group in the file")
        })
    }
}

/// Where the global heap collections and their objects are.
#[derive(Debug, Clone, Copy)]
pub(super) struct HeapPlacement<'a> {
    /// Address of each collection.
    pub(super) collection_addrs: &'a [u64],
    /// Location of each object, by 0-based ordinal.
    pub(super) locations: &'a [HeapObjectLocation],
}

impl HeapPlacement<'_> {
    /// The 12-byte heap ID of the object with this 1-based ordinal.
    fn heap_id(&self, ordinal: u32) -> Result<[u8; 12], String> {
        let found = (ordinal as usize)
            .checked_sub(1)
            .and_then(|index| self.locations.get(index))
            .and_then(|at| {
                let addr = self.collection_addrs.get(at.collection as usize)?;
                Some((*addr, at.index))
            });
        let (addr, index) = found.ok_or_else(|| {
            format!("internal writer error: global heap object {ordinal} was never placed")
        })?;
        let mut id = [0u8; 12];
        id[..8].copy_from_slice(&addr.to_le_bytes());
        id[8..].copy_from_slice(&index.to_le_bytes());
        Ok(id)
    }
}

/// The finished bytes of a patch.
#[derive(Debug, Clone, Copy)]
enum PatchBytes {
    Address([u8; 8]),
    HeapId([u8; 12]),
}

impl PatchBytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            PatchBytes::Address(bytes) => bytes,
            PatchBytes::HeapId(bytes) => bytes,
        }
    }
}

/// Overwrite the bytes at `pos`.
fn write_at(data: &mut [u8], pos: usize, bytes: &[u8]) -> Result<(), String> {
    pos.checked_add(bytes.len())
        .and_then(|end| data.get_mut(pos..end))
        .ok_or_else(|| {
            format!("internal writer error: an address at byte {pos} is outside its data")
        })?
        .copy_from_slice(bytes);
    Ok(())
}

/// [`ValueRefs`] on their way into the file.
#[derive(Default)]
pub(super) struct PlannedRefs<'a> {
    /// What was declared; `None` for data without addresses.
    source: Option<&'a ValueRefs>,
    /// Ordinal in the file's global heap of each heap object.
    ordinals: Vec<u32>,
    /// The finished patches of the element data, once placed.
    finished: Option<Vec<(usize, PatchBytes)>>,
}

impl<'a> PlannedRefs<'a> {
    /// Start with what a dataset or attribute declares.
    pub(super) fn new(refs: &'a ValueRefs) -> Self {
        let used = !refs.patches.is_empty() || !refs.heap.is_empty();
        Self {
            source: used.then_some(refs),
            ..Self::default()
        }
    }

    /// Hand the heap objects to the file's global heap.
    fn register(
        &mut self,
        targets: &RefTargets<'_>,
        gheap: &mut GlobalHeapWriter,
    ) -> Result<(), String> {
        let Some(source) = self.source else {
            return Ok(());
        };
        self.ordinals.reserve(source.heap.len());
        for object in &source.heap {
            let bytes = match object {
                HeapObject::Data(data) => {
                    let mut bytes = data.bytes.clone();
                    for patch in &data.patches {
                        if let PatchTarget::ObjectAddress(path) = &patch.target {
                            let addr = targets.find(path)?.addr;
                            write_at(&mut bytes, patch.pos, &addr.to_le_bytes())?;
                        }
                    }
                    bytes
                }
                HeapObject::Region { dataset, selection } => {
                    let target = targets.find(dataset)?;
                    let shape = target.shape.ok_or_else(|| {
                        format!("region reference target '/{dataset}' is a group, not a dataset")
                    })?;
                    let mut bytes = target.addr.to_le_bytes().to_vec();
                    bytes.extend(
                        selection::encode(selection, &shape)
                            .map_err(|e| format!("region reference to '/{dataset}': {e}"))?,
                    );
                    bytes
                }
            };
            self.ordinals.push(gheap.write_bytes(&bytes));
        }
        // Checked here as well, so that a wrong path is found before the heap
        // is laid out.
        for patch in &source.patches {
            if let PatchTarget::ObjectAddress(path) = &patch.target {
                targets.find(path)?;
            }
        }
        Ok(())
    }

    /// The heap ID of one of this data's own heap objects.
    fn heap_id(&self, index: usize, at: HeapPlacement<'_>) -> Result<[u8; 12], String> {
        at.heap_id(self.ordinals.get(index).copied().unwrap_or(0))
    }

    /// Fill in the heap IDs, now that every heap object has its place.
    fn place(
        &mut self,
        targets: &RefTargets<'_>,
        gheap: &mut GlobalHeapWriter,
        at: HeapPlacement<'_>,
    ) -> Result<(), String> {
        let Some(source) = self.source else {
            return Ok(());
        };
        for (object, &ordinal) in source.heap.iter().zip(&self.ordinals) {
            let HeapObject::Data(data) = object else {
                continue;
            };
            for patch in &data.patches {
                if let PatchTarget::HeapId(index) = patch.target {
                    let id = self.heap_id(index, at)?;
                    let bytes = gheap.object_mut(ordinal).ok_or_else(|| {
                        format!("internal writer error: no global heap object {ordinal}")
                    })?;
                    write_at(bytes, patch.pos, &id)?;
                }
            }
        }
        let mut finished = Vec::with_capacity(source.patches.len());
        for patch in &source.patches {
            let bytes = match &patch.target {
                PatchTarget::ObjectAddress(path) => {
                    PatchBytes::Address(targets.find(path)?.addr.to_le_bytes())
                }
                PatchTarget::HeapId(index) => PatchBytes::HeapId(self.heap_id(*index, at)?),
            };
            finished.push((patch.pos, bytes));
        }
        self.finished = Some(finished);
        Ok(())
    }

    /// Put the finished addresses into a copy of the element data.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the build path left out
    /// [`GroupPlan::place_value_refs`]: zeros would read as null references.
    pub(super) fn apply(&self, data: &mut [u8]) -> Result<(), OxiH5Error> {
        if self.source.is_none() {
            return Ok(());
        }
        let finished = self.finished.as_ref().ok_or_else(|| {
            OxiH5Error::Format(
                "internal writer error: references were never given their addresses".into(),
            )
        })?;
        finished
            .iter()
            .try_for_each(|(pos, bytes)| write_at(data, *pos, bytes.as_slice()))
            .map_err(OxiH5Error::Format)
    }
}

// ---------------------------------------------------------------------------
// Walks over the plan
// ---------------------------------------------------------------------------

/// Run `f` on the references of each attribute that has any.
fn for_each_attr<'a>(
    owner: &str,
    attrs: &mut [ResolvedAttr<'a>],
    f: &mut dyn FnMut(&mut PlannedRefs<'a>) -> Result<(), String>,
) -> Result<(), OxiH5Error> {
    for attr in attrs {
        if let ResolvedAttrKind::Values { refs, .. } = &mut attr.kind {
            f(refs).map_err(|e| {
                OxiH5Error::Format(format!("attribute '{}' of '/{owner}': {e}", attr.name))
            })?;
        }
    }
    Ok(())
}

impl<'a> GroupPlan<'a> {
    /// Every object of the file that a reference can name.
    ///
    /// Must run after [`GroupPlan::resolve_link_targets`], which has checked
    /// that every hard alias names an object.
    pub(super) fn ref_targets(&self, base: &'a Base<'a>) -> RefTargets<'a> {
        let mut targets = RefTargets {
            objects: HashMap::new(),
            aliases: HashMap::new(),
            base,
        };
        self.collect_ref_targets("", &mut targets);
        targets
    }

    fn collect_ref_targets(&self, prefix: &str, targets: &mut RefTargets<'a>) {
        let group = RefTarget {
            addr: self.oh_addr as u64,
            shape: None,
        };
        if !self.exists {
            targets.objects.insert(prefix.to_string(), group);
        }
        for ds in &self.datasets {
            let dataset = RefTarget {
                addr: ds.oh_addr as u64,
                shape: Some(Cow::Borrowed(&ds.desc.shape)),
            };
            let path = join(prefix, &ds.desc.name);
            targets.objects.insert(path, dataset);
        }
        for link in &self.node.links {
            if let LinkKind::HardAlias { target } = &link.kind {
                let target = target.trim_start_matches('/');
                targets.aliases.insert(join(prefix, &link.name), target);
            }
        }
        for grp in &self.groups {
            grp.collect_ref_targets(&join(prefix, &grp.node.name), targets);
        }
    }

    /// Run `f` on the references of every dataset and attribute, always in the
    /// same order.
    fn for_each_refs(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&mut PlannedRefs<'a>) -> Result<(), String>,
    ) -> Result<(), OxiH5Error> {
        for_each_attr(prefix, &mut self.attrs, f)?;
        for ds in &mut self.datasets {
            let path = join(prefix, &ds.desc.name);
            f(&mut ds.refs).map_err(|e| OxiH5Error::Format(format!("dataset '/{path}': {e}")))?;
            for_each_attr(&path, &mut ds.attrs, f)?;
        }
        for grp in &mut self.groups {
            let path = join(prefix, &grp.node.name);
            grp.for_each_refs(&path, f)?;
        }
        Ok(())
    }

    /// Hand the heap objects of all values to the file's global heap.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format`, naming the dataset or attribute, if a
    /// reference names no object of the file, if a region reference names a
    /// group, or if its selection does not fit the dataset.
    pub(super) fn register_value_refs(
        &mut self,
        targets: &RefTargets<'_>,
        gheap: &mut GlobalHeapWriter,
    ) -> Result<(), OxiH5Error> {
        self.for_each_refs("", &mut |refs| refs.register(targets, gheap))
    }

    /// Fill in all heap IDs, once the global heap has its layout.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if a heap object has no place, which would
    /// mean that the layout is not the one of `gheap`.
    pub(super) fn place_value_refs(
        &mut self,
        targets: &RefTargets<'_>,
        gheap: &mut GlobalHeapWriter,
        at: HeapPlacement<'_>,
    ) -> Result<(), OxiH5Error> {
        self.for_each_refs("", &mut |refs| refs.place(targets, gheap, at))
    }
}
