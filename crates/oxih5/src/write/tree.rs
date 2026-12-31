//! The writer's object model: a tree of groups, and the paths that navigate it.
//!
//! An HDF5 group is a recursive structure, and this module models it as one.
//! [`GroupNode`] holds datasets, sub-groups **and** attributes; the root group
//! is an ordinary node that happens to be nameless and pinned to a fixed
//! address, so it is planned and emitted by the same code as every other group
//! rather than by a parallel set of special cases.
//!
//! Every public entry point that takes a path resolves it here, through
//! [`split_path`] and [`group_mut`].  That matters twice over:
//!
//! * There is one definition of what a path *means*.  The five
//!   `name.contains('/')` rejections this replaced were five slightly different
//!   definitions of a name, none of which admitted a nested group.
//! * There is one definition of whether a name is *free* — [`name_taken`],
//!   which asks about datasets and sub-groups together.  Three of the old
//!   insertion points asked only about datasets, so a dataset could shadow a
//!   group: two links with the same name in one symbol table, which the format
//!   cannot represent and the reader resolves by whichever it meets first.

use oxih5_core::OxiH5Error;

use std::collections::{HashMap, HashSet};

use super::api_filters::{ScaleOffset, SzipCoding};
use super::attr_storage::AttrStorage;
use super::dtype::EncodedDtype;
use super::elem::{AttrDesc, ElemType};
use super::refs::ValueRefs;

/// Deepest path the writer will accept, counted in components.
///
/// Group nesting is planned, emitted and dropped by recursion, so an unbounded
/// path would turn a user-supplied string into a stack overflow.  Because every
/// group is reached by a path from the root, capping the path also caps the
/// tree: a group at depth *n* can only be created by a call carrying *n*
/// components.  64 is far past anything a real file uses.
pub(super) const MAX_PATH_DEPTH: usize = 64;

// ---------------------------------------------------------------------------
// Dataset descriptor
// ---------------------------------------------------------------------------

/// How a dataset's elements reach the file.
///
/// This replaced a `unlimited: bool` beside a `chunk_shape: Vec<usize>` that was
/// only meaningful when the flag was set — two fields that could disagree, and
/// one of which was silently ignored for a contiguous dataset.  Chunking and
/// unlimited extent are now what they actually are: one choice with its
/// parameters attached, and an unlimited dimension a *property* of chunked
/// storage rather than a synonym for it.
#[derive(Clone)]
pub(crate) enum Storage {
    /// One unbroken run of raw bytes, addressed directly by the layout message.
    Contiguous,
    /// Tiled into chunks and indexed by a B-tree — the only layout HDF5 lets a
    /// filter or an unlimited dimension apply to.
    Chunked {
        /// Chunk extent per dimension, as the caller supplied it.  A short
        /// vector is completed from the dataset shape; see
        /// [`super::chunked::chunk_shape_of`], which is the single definition of
        /// what a chunked dataset's tiles actually measure.
        chunk_shape: Vec<usize>,
        /// How far the dataset can grow, in the dataspace message.
        max_shape: MaxShape,
    },
    /// No data of its own, but a list of where it is.
    Virtual {
        /// The global heap object with that list.
        mapping: Vec<u8>,
        /// How far the dataset can grow, in the dataspace message.
        max_shape: MaxShape,
    },
}

/// Largest extent of each dimension of a dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MaxShape {
    /// The current extents.
    Fixed,
    /// The current extents, but no limit for dimension 0.
    UnlimitedDim0,
    /// As [`super::FileWriter::set_max_shape`] was told; `None` is no limit.
    Explicit(Vec<Option<usize>>),
}

impl MaxShape {
    /// Largest extent of dimension `d`, now `extent`; `None` without a limit.
    pub(crate) fn of(&self, d: usize, extent: usize) -> Option<usize> {
        match self {
            MaxShape::UnlimitedDim0 if d == 0 => None,
            MaxShape::Explicit(max) => max.get(d).copied().unwrap_or(Some(extent)),
            _ => Some(extent),
        }
    }
}

/// The filter pipeline applied to every chunk on its way to disk.
///
/// HDF5 records filters as an *ordered list* that a reader inverts in reverse.
/// This writer composes that list from the independent `set_*` entry points of
/// [`super::api_filters`], callable in any order — so it stores the *choice* of
/// each filter here and lets [`super::pipeline`] lay them down in the one
/// canonical order h5py writes.  A `Filter` with nothing set is never stored — the field it
/// lives behind is `None` for an unfiltered dataset.
#[derive(Clone, Copy, Default)]
pub(crate) struct Filter {
    /// Byte-transpose (shuffle, HDF5 filter id 2), applied first.
    pub(crate) shuffle: bool,
    /// zlib DEFLATE (HDF5 filter id 1) at this level (`0..=9`); `None` for no
    /// compression.  Recorded in the pipeline message's client data exactly as
    /// libhdf5 records it.
    pub(crate) deflate: Option<u8>,
    /// Fletcher-32 per-chunk checksum (HDF5 filter id 3), appended last.
    pub(crate) fletcher32: bool,
    /// Scale-offset (HDF5 filter id 6), applied before all others.
    pub(crate) scaleoffset: Option<ScaleOffset>,
    /// N-bit (HDF5 filter id 5), applied before shuffle.
    pub(crate) nbit: bool,
    /// szip (HDF5 filter id 4) with this many pixels per block, in deflate's
    /// place.
    pub(crate) szip: Option<(SzipCoding, u32)>,
}

impl Filter {
    /// Does this pipeline carry at least one filter?
    ///
    /// A `Filter` is only ever stored once a `set_*` call has turned something
    /// on, so this is `true` for every stored pipeline; it exists so the emitter
    /// can refuse to write an empty pipeline message rather than assume.
    pub(crate) fn is_active(&self) -> bool {
        self.shuffle || self.deflate.is_some() || self.fletcher32 || self.needs_datatype()
    }

    /// Is there a filter that only works for some datatypes or chunk shapes?
    pub(crate) fn needs_datatype(&self) -> bool {
        self.scaleoffset.is_some() || self.nbit || self.szip.is_some()
    }
}

/// One dataset, as the caller described it.
pub(crate) struct DatasetDesc {
    /// Link name within its group; never empty and never contains `'/'`.
    pub(crate) name: String,
    /// Raw little-endian payload, empty for a vlen-string dataset.
    pub(crate) raw: Vec<u8>,
    /// Current extent of each dimension.
    pub(crate) shape: Vec<usize>,
    /// On-disk element type.
    ///
    /// Meaningless when [`Self::dtype`] is set — a structured datatype names
    /// its own stride — which is why nothing reads this field directly: every
    /// size question goes through [`Self::elem_size`] and every byte question
    /// through [`Self::datatype_body`].
    pub(crate) elem_type: ElemType,
    /// A structured datatype (compound, vlen sequence, array, opaque,
    /// bitfield), encoded once when the dataset was declared.
    ///
    /// `None` for every dataset whose type an [`ElemType`] can name, which is
    /// every dataset the writer emitted before structured types existed.
    pub(crate) dtype: Option<EncodedDtype>,
    /// Attributes attached to the dataset's object header.
    pub(crate) attrs: Vec<AttrDesc>,
    /// Contiguous or chunked, and with what geometry.
    pub(crate) storage: Storage,
    /// Filter applied to every chunk; `None` for an unfiltered dataset.
    ///
    /// Only ever `Some` alongside [`Storage::Chunked`]: HDF5 has nowhere to
    /// record a per-chunk filtered length for a contiguous dataset, so
    /// [`super::FileWriter::set_deflate`] converts the storage as it sets this.
    pub(crate) filter: Option<Filter>,
    /// W0d: strings for a VLen-string dataset.  `None` for all other types.
    /// When `Some`, `elem_type` must be `ElemType::VlenStr`.
    pub(crate) vlen_strings: Option<Vec<String>>,
    /// G015: one raw byte block per element of a variable-length **sequence**
    /// dataset, each already serialised in the base type's byte order.
    ///
    /// `None` for every other dataset.  When `Some`, [`Self::dtype`] carries a
    /// class-9 sequence type and each element becomes a 16-byte global-heap
    /// reference, exactly as a vlen string does.
    pub(crate) vlen_seqs: Option<Vec<Vec<u8>>>,
    /// The file addresses inside [`Self::raw`], which is zero in their places,
    /// and the global heap objects that come with them.
    pub(crate) refs: ValueRefs,
    /// Position in the enclosing group's creation order, stamped on insertion
    /// by [`GroupNode::push_dataset`].
    pub(crate) creation_order: u64,
}

impl DatasetDesc {
    /// Do the elements hold file addresses, in [`Self::raw`]?
    pub(crate) fn has_addresses(&self) -> bool {
        !self.refs.patches.is_empty()
            || (self.vlen_seqs.is_none() && self.dtype.as_ref().is_some_and(|d| d.needs_patches))
    }

    /// Are the elements complete only once the file is laid out?
    pub(crate) fn has_heap_ids_or_addresses(&self) -> bool {
        self.vlen_strings.is_some() || self.vlen_seqs.is_some() || self.has_addresses()
    }

    /// On-disk size of one element, in bytes.
    ///
    /// **The** definition of a dataset's stride.  A structured datatype's
    /// element size comes from the encoded type, not from `elem_type`, and
    /// routing every caller through here is what keeps the chunk geometry, the
    /// fill value, the shuffle filter's client data and the layout message from
    /// disagreeing with the datatype message the header actually carries.
    pub(crate) fn elem_size(&self) -> usize {
        match &self.dtype {
            Some(encoded) => encoded.elem_size,
            None => self.elem_type.byte_size(),
        }
    }

    /// The dataset's datatype message body, when it is a structured type.
    pub(crate) fn datatype_body(&self) -> Option<&[u8]> {
        self.dtype.as_ref().map(|encoded| encoded.body.as_slice())
    }

    /// Byte size of the dataset's *unfiltered* element data.
    ///
    /// For VlenStr datasets this is `n_strings × 16` (one 16-byte global-heap
    /// reference per element); for all other datasets it is `raw.len()`.  A
    /// chunked dataset's on-disk footprint is **not** this — see
    /// [`super::payload::Payload`], which is what the layout pass reserves.
    pub(crate) fn data_len(&self) -> usize {
        match (&self.vlen_strings, &self.vlen_seqs) {
            (Some(strings), _) => strings.len() * 16,
            (None, Some(seqs)) => seqs.len() * 16,
            (None, None) => self.raw.len(),
        }
    }

    /// The chunk shape and the largest extents, for a chunked dataset.
    pub(crate) fn chunked(&self) -> Option<(&[usize], &MaxShape)> {
        match &self.storage {
            Storage::Contiguous | Storage::Virtual { .. } => None,
            Storage::Chunked {
                chunk_shape,
                max_shape,
            } => Some((chunk_shape, max_shape)),
        }
    }

    /// Largest extent of each dimension.
    pub(crate) fn max_shape(&self) -> &MaxShape {
        match &self.storage {
            Storage::Contiguous => &MaxShape::Fixed,
            Storage::Chunked { max_shape, .. } | Storage::Virtual { max_shape, .. } => max_shape,
        }
    }

    /// The list of sources, for a virtual dataset.
    pub(crate) fn virtual_mapping(&self) -> Option<&[u8]> {
        match &self.storage {
            Storage::Virtual { mapping, .. } => Some(mapping),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Links that own no object
// ---------------------------------------------------------------------------

/// A link whose target is *named* rather than owned.
///
/// A dataset or a sub-group is an object the writer lays out and then links to.
/// These three are the other case: the link exists, the object it names does
/// not belong to it, and in two of the three the target is not even an address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LinkKind {
    /// A second hard link to an object already in this file, named by its path.
    ///
    /// Resolved to an object-header address after the layout pass — see
    /// [`super::plan::GroupPlan::fill_link_targets`] — and it also raises that
    /// object's header reference count, which is what makes the file honest
    /// about how many names reach it.
    HardAlias {
        /// Path of the target object, from the file root.
        target: String,
    },
    /// A soft link: an in-file path resolved at *read* time, so the target need
    /// not exist and may be created later by someone else.
    Soft {
        /// Absolute (`/a/b`) or relative to the group holding the link.
        path: String,
    },
    /// An external link: a path inside a different HDF5 file.
    External {
        /// File name, resolved relative to this file's directory when read.
        file: String,
        /// Path of the object within that file.
        path: String,
    },
}

/// One link of a group that owns no object of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LinkDesc {
    /// Link name within its group; never empty and never contains `'/'`.
    pub(crate) name: String,
    /// What the link points at.
    pub(crate) kind: LinkKind,
    /// Position in the group's creation order, assigned when the link was made.
    pub(crate) creation_order: u64,
}

// ---------------------------------------------------------------------------
// Group node
// ---------------------------------------------------------------------------

/// How a group stores the list of its members.
///
/// HDF5 has two unrelated encodings and a group uses exactly one of them.  The
/// writer picks [`GroupStyle::SymbolTable`] unless something forces its hand,
/// because that is the encoding every HDF5 release since 1.0 can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupStyle {
    /// Version-1 B-tree over symbol table nodes, plus a local heap.
    ///
    /// Expresses hard links and soft links, and nothing else: a symbol table
    /// entry has no link-type field.
    SymbolTable,
    /// Link messages in the object header, or a fractal heap and a version-2
    /// B-tree once there are too many of them.
    ///
    /// Every link carries an explicit type, so this is the only encoding that
    /// can hold an external link — and the only one that can record creation
    /// order.
    LinkMessage,
}

/// One group of the file: its datasets, its sub-groups, its links, and its
/// attributes.
///
/// The root group is a `GroupNode` whose name is empty.  Nothing else
/// distinguishes it: it carries attributes like any group, its links are sorted
/// and chunked like any group's, and only its object-header *address* is fixed
/// by the format.
pub(crate) struct GroupNode {
    /// Link name within the parent group; empty for the root group.
    pub(crate) name: String,
    /// Datasets directly in this group, in declaration order.
    pub(crate) datasets: Vec<DatasetDesc>,
    /// Sub-groups, in creation order.
    pub(crate) groups: Vec<GroupNode>,
    /// Links to objects this group does not own, in creation order.
    pub(crate) links: Vec<LinkDesc>,
    /// Attributes attached to this group's object header.
    pub(crate) attrs: Vec<AttrDesc>,
    /// How this group's member list is stored.
    pub(crate) style: GroupStyle,
    /// When set, every link records its creation order and the group declares
    /// that it tracks it.  Implies [`GroupStyle::LinkMessage`], which is the
    /// only style with anywhere to put the field.
    pub(crate) track_order: bool,
    /// When set, a dense group also has an index by creation order.  Implies
    /// [`Self::track_order`].
    pub(crate) index_order: bool,
    /// One past the highest creation order handed out in this group.
    pub(crate) next_creation_order: u64,
    /// Position in the *parent* group's creation order; 0 for the root.
    pub(crate) creation_order: u64,
    /// How this group stores its attributes.
    pub(crate) attr_storage: AttrStorage,
    /// The same for the datasets of this group that differ from the default.
    pub(crate) dataset_attr_storage: HashMap<String, AttrStorage>,
    /// Names of all members, so that a check for duplicates takes the same time
    /// in a group of any size.
    names: HashSet<String>,
}

impl GroupNode {
    /// Create an empty group named `name`; pass `""` for the root group.
    pub(super) fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            datasets: Vec::new(),
            groups: Vec::new(),
            links: Vec::new(),
            attrs: Vec::new(),
            style: GroupStyle::SymbolTable,
            track_order: false,
            index_order: false,
            next_creation_order: 0,
            creation_order: 0,
            attr_storage: AttrStorage::default(),
            dataset_attr_storage: HashMap::new(),
            names: HashSet::new(),
        }
    }

    /// Take the next creation order value for a member of this group.
    fn take_creation_order(&mut self) -> u64 {
        let order = self.next_creation_order;
        self.next_creation_order = order.saturating_add(1);
        order
    }

    /// Add a dataset, stamping it with this group's next creation order.
    ///
    /// Every member goes in through one of these three, which is what makes a
    /// group's creation order a single sequence across all three kinds rather
    /// than three independent ones that cannot be interleaved again.
    pub(super) fn push_dataset(&mut self, mut desc: DatasetDesc) {
        desc.creation_order = self.take_creation_order();
        self.names.insert(desc.name.clone());
        self.datasets.push(desc);
    }

    /// Add a sub-group, stamping it with this group's next creation order.
    pub(super) fn push_group(&mut self, mut node: GroupNode) {
        node.creation_order = self.take_creation_order();
        self.names.insert(node.name.clone());
        self.groups.push(node);
    }

    /// Add a link, stamping it with this group's next creation order.
    pub(super) fn push_link(&mut self, mut link: LinkDesc) {
        link.creation_order = self.take_creation_order();
        self.names.insert(link.name.clone());
        self.links.push(link);
    }

    /// Move this group to link-message storage.
    ///
    /// Called by every entry point that needs something the symbol table cannot
    /// express, and idempotent so that repeated requests are free.
    pub(super) fn require_link_messages(&mut self) {
        self.style = GroupStyle::LinkMessage;
    }

    /// Does this group store its members as link messages?
    pub(crate) fn is_link_style(&self) -> bool {
        matches!(self.style, GroupStyle::LinkMessage)
    }
}

/// Is `name` already used by a dataset, a sub-group or a link of `node`?
///
/// All three kinds become links in the same member list, where one name can
/// only mean one thing, so all three have to be consulted at every insertion
/// point.
pub(super) fn name_taken(node: &GroupNode, name: &str) -> bool {
    node.names.contains(name)
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// Split an HDF5 path into its components.
///
/// A single leading `/` is optional and changes nothing: paths are always
/// resolved from the root group.  `"/"` and `""` both name the root group
/// itself and yield no components.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if a component is empty (`"a//b"`, `"a/"`,
/// `"//a"`), if a component is `"."` or `".."` — the writer has no notion of a
/// current or parent directory and silently treating them as names would create
/// links no reader can address — if a component contains a NUL byte, which
/// libhdf5 stores C-string-terminated so an interior NUL silently truncates the
/// on-disk name and collapses distinct links into duplicates, or if the path is
/// deeper than [`MAX_PATH_DEPTH`].
pub(super) fn split_path(path: &str) -> Result<Vec<&str>, OxiH5Error> {
    // Exactly one leading separator is stripped, so `"//a"` still carries an
    // empty component and is rejected below rather than silently accepted.
    let rest = path.strip_prefix('/').unwrap_or(path);
    if rest.is_empty() {
        return Ok(Vec::new());
    }

    let segments: Vec<&str> = rest.split('/').collect();
    if segments.len() > MAX_PATH_DEPTH {
        return Err(OxiH5Error::Format(format!(
            "path '{path}' is {} components deep, over the writer's limit of {MAX_PATH_DEPTH}",
            segments.len()
        )));
    }
    for segment in &segments {
        if segment.is_empty() {
            return Err(OxiH5Error::Format(format!(
                "path '{path}' has an empty component"
            )));
        }
        if *segment == "." || *segment == ".." {
            return Err(OxiH5Error::Format(format!(
                "path '{path}' has a '{segment}' component, which the writer does not resolve"
            )));
        }
        if segment.contains('\0') {
            // libhdf5 stores each link name NUL-terminated, so an interior NUL
            // truncates the on-disk name: two distinct requests ("a\0b", "a\0c")
            // would both become the link "a" — a duplicate the format cannot
            // represent. Reject it here, at the one seam every entry point uses.
            return Err(OxiH5Error::Format(format!(
                "path '{path}' has a component containing a NUL byte, \
                 which an HDF5 link name may not contain"
            )));
        }
    }
    Ok(segments)
}

/// Resolve `segments` to a group, relative to `node`.
///
/// With `create = true` this is h5py's `create_intermediate_group=True`: every
/// missing component becomes a new, empty group.  With `create = false` a
/// missing component is an error, which is what attribute lookup wants — an
/// attribute on a path that does not exist is a caller mistake, not a request
/// to build the path.
///
/// # Errors
///
/// Returns `OxiH5Error::NotFound` if a component does not exist and `create` is
/// false, and `OxiH5Error::Format` if a component names an existing dataset,
/// which can never also be a group.
pub(super) fn group_mut<'a>(
    node: &'a mut GroupNode,
    segments: &[&str],
    create: bool,
) -> Result<&'a mut GroupNode, OxiH5Error> {
    let Some((head, tail)) = segments.split_first() else {
        return Ok(node);
    };

    let index = match node.groups.iter().position(|grp| grp.name == *head) {
        Some(index) => index,
        None => {
            if !create {
                return Err(OxiH5Error::NotFound(format!("group '{head}' not found")));
            }
            if node.datasets.iter().any(|ds| ds.name == *head) {
                return Err(OxiH5Error::Format(format!(
                    "'{head}' is a dataset and cannot also be a group"
                )));
            }
            if node.links.iter().any(|link| link.name == *head) {
                // A link may well *resolve* to a group, but the writer builds a
                // tree of objects it owns and a link owns nothing; creating the
                // group here would make two members of the same name.
                return Err(OxiH5Error::Format(format!(
                    "'{head}' is a link and cannot also be a group"
                )));
            }
            node.push_group(GroupNode::new(head));
            node.groups.len() - 1
        }
    };

    match node.groups.get_mut(index) {
        Some(child) => group_mut(child, tail, create),
        // Unreachable: `index` was either found in, or just pushed onto, this
        // very vector.  Reported rather than indexed so that a future edit
        // cannot turn it into a panic.
        None => Err(OxiH5Error::Format(format!(
            "internal writer error: group '{head}' vanished during path resolution"
        ))),
    }
}

/// Resolve `path` to the group that will hold a new object and the name it will
/// take there, creating intermediate groups on the way.
///
/// This is the single insertion point behind every `write_dataset_*` /
/// `create_*` entry point, which is what makes the duplicate check uniform.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if `path` is malformed (see [`split_path`]),
/// names nothing at all (`""`, `"/"`), or if the final name is already used by
/// a dataset or a sub-group; `OxiH5Error::NotFound` never escapes, since
/// intermediate groups are created.
pub(super) fn insertion_point<'a, 'p>(
    root: &'a mut GroupNode,
    path: &'p str,
    what: &str,
) -> Result<(&'a mut GroupNode, &'p str), OxiH5Error> {
    let segments = split_path(path)?;
    let Some((&name, parents)) = segments.split_last() else {
        return Err(OxiH5Error::Format(format!("{what} name must not be empty")));
    };

    let parent = group_mut(root, parents, true)?;
    if name_taken(parent, name) {
        return Err(OxiH5Error::Format(format!(
            "'{path}' already exists: a dataset or group named '{name}' is already in that group"
        )));
    }
    Ok((parent, name))
}

/// Resolve `path` to the attribute list of a dataset or a group, at any depth.
///
/// `"/"` and `""` name the root group.  Otherwise the final component is looked
/// up as a **dataset first** and only then as a sub-group: a bare name has
/// always meant a root dataset, and callers that pass one must keep getting
/// one even once a group of the same name could exist — which, thanks to
/// [`name_taken`], it cannot.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if `path` is malformed, and
/// `OxiH5Error::NotFound` if it names no dataset or group.
pub(super) fn attrs_mut<'a>(
    root: &'a mut GroupNode,
    path: &str,
) -> Result<&'a mut Vec<AttrDesc>, OxiH5Error> {
    let segments = split_path(path)?;
    let Some((&name, parents)) = segments.split_last() else {
        return Ok(&mut root.attrs);
    };

    let parent = group_mut(root, parents, false)?;

    // Positions first, borrows second: taking the mutable borrow inside the
    // lookup would hold an immutable borrow of `parent` across it.
    if let Some(index) = parent.datasets.iter().position(|ds| ds.name == name) {
        if let Some(ds) = parent.datasets.get_mut(index) {
            return Ok(&mut ds.attrs);
        }
    }
    if let Some(index) = parent.groups.iter().position(|grp| grp.name == name) {
        if let Some(grp) = parent.groups.get_mut(index) {
            return Ok(&mut grp.attrs);
        }
    }
    if parent.links.iter().any(|link| link.name == name) {
        // A link has no object header of its own, so it has nowhere to put an
        // attribute; say so rather than reporting the name as missing.
        return Err(OxiH5Error::Format(format!(
            "'{path}' is a link, which has no object header to carry an attribute"
        )));
    }
    Err(OxiH5Error::NotFound(format!(
        "'{path}' names no dataset or group"
    )))
}

/// Resolve `path` to the group that holds it, for a link insertion.
///
/// Separate from [`insertion_point`] only in what it returns: a link needs the
/// group node itself (to record creation order and, for an external link, to
/// switch the group's storage style), not just its member lists.
///
/// # Errors
///
/// As [`insertion_point`].
pub(super) fn link_insertion_point<'a, 'p>(
    root: &'a mut GroupNode,
    path: &'p str,
) -> Result<(&'a mut GroupNode, &'p str), OxiH5Error> {
    insertion_point(root, path, "link")
}

/// Resolve `path` to a dataset, at any depth.
///
/// Unlike [`attrs_mut`] this never falls back to a group: a caller that wants to
/// change how a *dataset* is stored has named a dataset or made a mistake, and
/// silently succeeding on a group would leave the request with no effect at all.
///
/// # Errors
///
/// Returns `OxiH5Error::Format` if `path` is malformed or names the root group,
/// and `OxiH5Error::NotFound` if it names no dataset — including when it names a
/// group, which is reported as such rather than as a missing object.
pub(super) fn dataset_mut<'a>(
    root: &'a mut GroupNode,
    path: &str,
) -> Result<&'a mut DatasetDesc, OxiH5Error> {
    let segments = split_path(path)?;
    let Some((&name, parents)) = segments.split_last() else {
        return Err(OxiH5Error::Format(
            "the root group is not a dataset".to_string(),
        ));
    };

    let parent = group_mut(root, parents, false)?;
    // Position first, borrow second: taking the mutable borrow inside the lookup
    // would hold an immutable borrow of `parent` across it.
    if let Some(index) = parent.datasets.iter().position(|ds| ds.name == name) {
        if let Some(ds) = parent.datasets.get_mut(index) {
            return Ok(ds);
        }
    }
    if parent.groups.iter().any(|grp| grp.name == name) {
        return Err(OxiH5Error::Format(format!(
            "'{path}' is a group, not a dataset"
        )));
    }
    Err(OxiH5Error::NotFound(format!("'{path}' names no dataset")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> GroupNode {
        GroupNode::new("")
    }

    fn dataset(name: &str) -> DatasetDesc {
        DatasetDesc {
            name: name.to_string(),
            raw: Vec::new(),
            shape: vec![0],
            elem_type: ElemType::U8,
            dtype: None,
            attrs: Vec::new(),
            storage: Storage::Contiguous,
            filter: None,
            vlen_strings: None,
            vlen_seqs: None,
            refs: ValueRefs::default(),
            creation_order: 0,
        }
    }

    fn soft_link(name: &str, path: &str) -> LinkDesc {
        LinkDesc {
            name: name.to_string(),
            kind: LinkKind::Soft {
                path: path.to_string(),
            },
            creation_order: 0,
        }
    }

    #[test]
    fn a_leading_slash_is_optional_and_the_root_has_no_components() {
        assert_eq!(split_path("a/b/c").expect("relative"), vec!["a", "b", "c"]);
        assert_eq!(split_path("/a/b/c").expect("absolute"), vec!["a", "b", "c"]);
        assert_eq!(split_path("x").expect("bare"), vec!["x"]);
        assert!(split_path("/").expect("root").is_empty());
        assert!(split_path("").expect("empty").is_empty());
    }

    #[test]
    fn malformed_paths_are_rejected() {
        for path in ["a//b", "a/", "//a", "a/./b", "a/../b", "/.", ".."] {
            assert!(
                split_path(path).is_err(),
                "'{path}' should have been rejected"
            );
        }
    }

    #[test]
    fn a_component_containing_a_nul_is_rejected() {
        // B015: libhdf5 truncates a link name at an interior NUL, so "a\0b" and
        // "a\0c" would both collapse to the link "a" — a silent duplicate. The
        // one path seam must reject a NUL in any component, at any depth.
        for path in ["a\0b", "a\0c", "/a\0b", "g/a\0b", "a\0b/c", "\0"] {
            let err = split_path(path).expect_err("NUL component must be rejected");
            assert!(
                matches!(err, OxiH5Error::Format(_)) && format!("{err}").contains("NUL"),
                "{err}"
            );
        }
        // A NUL is the *only* new rejection: ordinary names with dots or spaces,
        // which libhdf5 accepts, must still split cleanly.
        assert_eq!(split_path("a.b/c d").expect("ordinary"), vec!["a.b", "c d"]);
    }

    #[test]
    fn paths_deeper_than_the_cap_are_rejected() {
        let ok = vec!["g"; MAX_PATH_DEPTH].join("/");
        assert_eq!(split_path(&ok).expect("at the cap").len(), MAX_PATH_DEPTH);

        let too_deep = vec!["g"; MAX_PATH_DEPTH + 1].join("/");
        let err = split_path(&too_deep).expect_err("over the cap");
        assert!(
            format!("{err}").contains("over the writer's limit"),
            "{err}"
        );
    }

    #[test]
    fn intermediate_groups_are_created_on_demand() {
        let mut root = tree();
        let deep = group_mut(&mut root, &["a", "b", "c"], true).expect("create");
        deep.datasets.push(dataset("x"));

        // Same walk again must land on the same node, not build a second one.
        let again = group_mut(&mut root, &["a", "b", "c"], true).expect("revisit");
        assert_eq!(again.datasets.len(), 1);
        assert_eq!(root.groups.len(), 1);
        assert_eq!(root.groups[0].name, "a");
    }

    #[test]
    fn lookup_without_create_reports_a_missing_group() {
        let mut root = tree();
        let Err(err) = group_mut(&mut root, &["nope"], false) else {
            panic!("a missing group must not be created");
        };
        assert!(matches!(err, OxiH5Error::NotFound(_)), "{err}");
        assert!(root.groups.is_empty(), "a failed lookup must not mutate");
    }

    #[test]
    fn a_dataset_name_cannot_be_walked_through_as_a_group() {
        let mut root = tree();
        root.push_dataset(dataset("a"));
        let Err(err) = group_mut(&mut root, &["a", "b"], true) else {
            panic!("a dataset must not be walked through");
        };
        assert!(format!("{err}").contains("cannot also be a group"), "{err}");
    }

    #[test]
    fn name_taken_sees_every_kind() {
        let mut root = tree();
        root.push_dataset(dataset("ds"));
        root.push_group(GroupNode::new("grp"));
        root.push_link(soft_link("lnk", "/ds"));
        assert!(name_taken(&root, "ds"));
        assert!(name_taken(&root, "grp"));
        assert!(name_taken(&root, "lnk"), "a link owns its name too");
        assert!(!name_taken(&root, "other"));
    }

    /// A link is a member of its group like any other, so nothing may reuse its
    /// name and nothing may be built underneath it.
    #[test]
    fn a_link_name_is_neither_reusable_nor_walkable() {
        let mut root = tree();
        root.push_link(soft_link("alias", "/ds"));

        let Err(err) = insertion_point(&mut root, "alias", "dataset") else {
            panic!("a link's name is taken");
        };
        assert!(format!("{err}").contains("already exists"), "{err}");

        let Err(err) = group_mut(&mut root, &["alias", "deeper"], true) else {
            panic!("a link must not be walked through");
        };
        assert!(format!("{err}").contains("is a link"), "{err}");
        assert!(root.groups.is_empty(), "a failed walk must not mutate");

        // And an attribute on a link is refused with a reason, not reported as
        // a missing object.
        let Err(err) = attrs_mut(&mut root, "alias") else {
            panic!("a link carries no attributes");
        };
        assert!(matches!(err, OxiH5Error::Format(_)), "{err}");
        assert!(format!("{err}").contains("no object header"), "{err}");
    }

    /// Creation order is handed out once per member and never reused.
    #[test]
    fn creation_order_is_monotonic_within_a_group() {
        let mut root = tree();
        assert_eq!(root.take_creation_order(), 0);
        assert_eq!(root.take_creation_order(), 1);
        assert_eq!(root.take_creation_order(), 2);
        assert_eq!(root.next_creation_order, 3);
    }

    /// A group starts old-style and only ever moves one way.
    #[test]
    fn requiring_link_messages_is_idempotent() {
        let mut root = tree();
        assert!(!root.is_link_style());
        root.require_link_messages();
        assert!(root.is_link_style());
        root.require_link_messages();
        assert!(root.is_link_style());
    }

    /// A structured datatype's stride comes from the encoded type, never from
    /// the placeholder `elem_type` beside it.
    #[test]
    fn elem_size_prefers_the_encoded_datatype() {
        let mut ds = dataset("rec");
        assert_eq!(ds.elem_size(), 1, "u8 placeholder");
        ds.dtype = Some(crate::write::dtype::EncodedDtype {
            body: vec![0u8; 8],
            elem_size: 12,
            label: "test".to_string(),
            vlen_width: None,
            needs_patches: false,
        });
        assert_eq!(ds.elem_size(), 12);
        assert_eq!(ds.datatype_body().map(<[u8]>::len), Some(8));
    }

    #[test]
    fn insertion_refuses_a_name_of_either_kind() {
        let mut root = tree();
        root.push_dataset(dataset("ds"));
        root.push_group(GroupNode::new("grp"));
        assert!(insertion_point(&mut root, "ds", "dataset").is_err());
        assert!(insertion_point(&mut root, "grp", "dataset").is_err());
        assert!(insertion_point(&mut root, "", "dataset").is_err());
        assert!(insertion_point(&mut root, "/", "dataset").is_err());

        let (parent, name) = insertion_point(&mut root, "/a/b/fresh", "dataset").expect("fresh");
        assert_eq!(name, "fresh");
        assert!(parent.datasets.is_empty());
    }

    #[test]
    fn attrs_resolve_to_root_datasets_and_groups_at_any_depth() {
        let mut root = tree();
        {
            let (parent, name) = insertion_point(&mut root, "a/b/x", "dataset").expect("x");
            parent.push_dataset(dataset(name));
        }
        root.push_dataset(dataset("top"));

        // Root group, both spellings.
        assert!(attrs_mut(&mut root, "/").is_ok());
        assert!(attrs_mut(&mut root, "").is_ok());
        // A bare name still finds the root dataset.
        assert!(attrs_mut(&mut root, "top").is_ok());
        assert!(attrs_mut(&mut root, "/top").is_ok());
        // A nested group, and a nested dataset.
        assert!(attrs_mut(&mut root, "a/b").is_ok());
        assert!(attrs_mut(&mut root, "/a/b/x").is_ok());
        // Nothing of that name anywhere.
        assert!(attrs_mut(&mut root, "a/b/nope").is_err());
        assert!(attrs_mut(&mut root, "nope/x").is_err());
    }

    /// Dataset lookup is stricter than attribute lookup: it never settles for a
    /// group, and it says so rather than reporting the object as missing.
    #[test]
    fn dataset_lookup_refuses_groups_and_the_root() {
        let mut root = tree();
        {
            let (parent, name) = insertion_point(&mut root, "a/b/x", "dataset").expect("x");
            parent.push_dataset(dataset(name));
        }
        root.push_dataset(dataset("top"));
        root.push_group(GroupNode::new("grp"));

        assert_eq!(dataset_mut(&mut root, "top").expect("top").name, "top");
        assert_eq!(dataset_mut(&mut root, "/a/b/x").expect("nested").name, "x");

        let Err(err) = dataset_mut(&mut root, "grp") else {
            panic!("a group is not a dataset");
        };
        assert!(format!("{err}").contains("is a group"), "{err}");
        assert!(matches!(
            dataset_mut(&mut root, "/"),
            Err(OxiH5Error::Format(_))
        ));
        assert!(matches!(
            dataset_mut(&mut root, "nope"),
            Err(OxiH5Error::NotFound(_))
        ));
        assert!(matches!(
            dataset_mut(&mut root, "a/b/nope"),
            Err(OxiH5Error::NotFound(_))
        ));
        // A missing *parent* must not be created on the way to a lookup.
        assert!(dataset_mut(&mut root, "fresh/x").is_err());
        assert_eq!(
            root.groups
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "grp"],
            "a failed lookup must not create the groups on its path"
        );
    }

    /// A dataset and a group of the same name in one group resolve differently,
    /// so the tie-break has to be pinned even though `name_taken` makes the
    /// situation unreachable through the public API.
    #[test]
    fn attribute_lookup_prefers_a_dataset_over_a_group() {
        let mut root = tree();
        root.push_group(GroupNode::new("dup"));
        root.push_dataset(dataset("dup"));

        let attrs = attrs_mut(&mut root, "dup").expect("dup");
        attrs.push(AttrDesc {
            name: "marker".to_string(),
            kind: super::super::elem::AttrKind::I32(1),
        });
        assert_eq!(root.datasets[0].attrs.len(), 1, "dataset must win");
        assert!(root.groups[0].attrs.is_empty());
    }
}
