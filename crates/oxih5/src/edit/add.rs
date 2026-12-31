//! Adding objects, links and attributes.

use std::collections::{BTreeMap, HashSet};

use oxih5_core::OxiH5Error;
use oxih5_format::edit::{add_links, set_attributes, Changes, LinkTarget, ObjectHeader};
use oxih5_format::header;

use super::{FileEditor, TreeK};
use crate::links::{list_children, GroupRef};
use crate::write::{additions, Additions, Base, ExistingObject, NodeWidths};
use crate::{DatasetInfo, File, FileWriter};

impl FileEditor {
    /// Add everything that `writer` describes: datasets, groups, links and
    /// attributes.
    ///
    /// A group that is in the file already gets the new members and attributes,
    /// and keeps its own; all others are created. An attribute that is there
    /// already is replaced. Hard links and references find objects of the
    /// writer first, then those of the file.
    ///
    /// Options for the storage of links and attributes, such as
    /// [`FileWriter::set_track_order`], only count for groups that are created.
    ///
    /// ```
    /// use oxih5::{FileEditor, FileWriter};
    ///
    /// # let path = std::env::temp_dir().join("oxih5_doctest_add.h5");
    /// # let mut first = FileWriter::new();
    /// # first.write_dataset_f64("run1/speed", &[1.0], &[1])?;
    /// # first.build(&path)?;
    /// let mut more = FileWriter::new();
    /// more.write_dataset_f64("run2/speed", &[2.5, 3.5], &[2])?;
    /// // The writer has to know a group before it takes attributes for it.
    /// more.create_group("run1")?;
    /// more.write_f64_attr("run1", "mean", 1.0)?;
    ///
    /// let mut editor = FileEditor::open(&path)?;
    /// editor.add(&more)?;
    /// # assert_eq!(oxih5::open(&path)?.dataset("run2/speed")?.as_f64()?, [2.5, 3.5]);
    /// # std::fs::remove_file(&path)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when a name is in use, except by a group where
    /// the writer has one too, and for everything that
    /// [`FileWriter::build`] refuses.
    pub fn add(&mut self, writer: &FileWriter) -> Result<(), OxiH5Error> {
        self.change(|view, changes| {
            let root = view.header_addr_of("/")?;
            apply(view, changes, writer, root)
        })
    }

    /// Give the dataset or group at `path` the attributes that `writer` has on
    /// its root group. Attributes with the same names are replaced, others stay.
    ///
    /// References in the attributes find objects of the file.
    ///
    /// ```
    /// use oxih5::{FileEditor, FileWriter};
    ///
    /// # let path = std::env::temp_dir().join("oxih5_doctest_attrs.h5");
    /// # let mut first = FileWriter::new();
    /// # first.write_dataset_f64("speed", &[1.0], &[1])?;
    /// # first.build(&path)?;
    /// let mut attributes = FileWriter::new();
    /// attributes.write_f64_attr("/", "limit", 130.0)?;
    ///
    /// let mut editor = FileEditor::open(&path)?;
    /// editor.set_attributes("speed", &attributes)?;
    /// # assert_eq!(oxih5::open(&path)?.attr_views("speed")?[0].as_f64(), Some(130.0));
    /// # std::fs::remove_file(&path)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::NotFound`] without an object at `path`, and
    /// [`OxiH5Error::Format`] when `writer` has datasets, groups or links, or
    /// when an attribute is larger than 64 KiB and the object has the oldest
    /// kind of header, which cannot refer to one stored elsewhere.
    pub fn set_attributes(&mut self, path: &str, writer: &FileWriter) -> Result<(), OxiH5Error> {
        if writer.has_members() {
            return Err(OxiH5Error::Format(
                "set_attributes takes a writer with attributes only".into(),
            ));
        }
        self.change(|view, changes| {
            let object = view.header_addr_of(path)?;
            apply(view, changes, writer, object)
        })
    }
}

/// Add what `writer` has, with its root group standing for the object at `root`.
fn apply(
    view: &File,
    changes: &mut Changes<'_>,
    writer: &FileWriter,
    root: u64,
) -> Result<(), OxiH5Error> {
    let find = |path: &str| existing(view, path);
    let k = TreeK::read(&view.data)?;
    let base = Base {
        root: Some(root),
        find: Some(&find),
        widths: NodeWidths {
            snod: 2 * usize::from(k.group_leaf),
            group: 2 * usize::from(k.group_internal),
            chunk: 2 * usize::from(k.chunk),
        },
    };
    let start = changes.allocate(0)?;
    let Additions {
        bytes,
        groups,
        references,
    } = additions(writer, &base, start)?;
    if changes.append(&bytes)? != start {
        return Err(OxiH5Error::Format(
            "new blocks went to another place than planned".into(),
        ));
    }

    // Two paths of the writer can lead to one group of the file.
    let mut by_address: BTreeMap<u64, (Vec<_>, Vec<_>)> = BTreeMap::new();
    for group in groups {
        let (links, attributes) = by_address.entry(group.address).or_default();
        links.extend(group.links);
        attributes.extend(group.attributes);
    }
    let k = [k.group_leaf, k.group_internal];
    for (address, (links, attributes)) in by_address {
        check_names(view, address, &links)?;
        let mut header = ObjectHeader::read(changes, address)?;
        add_links(changes, &mut header, k, &links)?;
        set_attributes(changes, &mut header, &attributes)?;
        header.write(changes)?;
    }
    for (address, count) in references {
        let mut header = ObjectHeader::read(changes, address)?;
        header.add_references(changes, count)?;
        header.write(changes)?;
    }
    Ok(())
}

/// The object at `path`, which has no leading `/`. Links are followed, but not
/// into other files.
fn existing(view: &File, path: &str) -> Option<ExistingObject> {
    let address = view.header_addr_of(&format!("/{path}")).ok()?;
    if GroupRef::at(&view.data, address).is_ok() {
        return Some(ExistingObject {
            address,
            is_group: true,
            shape: None,
        });
    }
    // Neither a committed datatype nor a dataset that cannot be read has a
    // shape, but both can have links and references to them.
    header::parse_messages(&view.data, address).ok()?;
    let shape = DatasetInfo::read(view, address, path).ok();
    Some(ExistingObject {
        address,
        is_group: false,
        shape: shape.map(|info| info.shape().to_vec()),
    })
}

/// Make sure that no name is in use.
fn check_names(
    view: &File,
    address: u64,
    links: &[(String, LinkTarget)],
) -> Result<(), OxiH5Error> {
    if links.is_empty() {
        return Ok(());
    }
    let children = list_children(&view.data, GroupRef::at(&view.data, address)?)?;
    let mut names: HashSet<&str> = children.iter().map(|(name, _)| name.as_str()).collect();
    for (name, _) in links {
        if !names.insert(name) {
            return Err(OxiH5Error::Format(format!(
                "a group of the file already has a member '{name}'"
            )));
        }
    }
    Ok(())
}
