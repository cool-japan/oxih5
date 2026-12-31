//! `FileWriter` methods that choose how an object stores its attributes.

use oxih5_core::OxiH5Error;

use super::attr_storage::{options_mut, too_many_tracked, MAX_TRACKED_ATTRIBUTES};
use super::elem::AttrDesc;
use super::tree::attrs_mut;
use super::FileWriter;

/// Attributes among `attrs`, without the entries that stand for a fill value or
/// a layout; those have names that start with a NUL.
fn count(attrs: &[AttrDesc]) -> usize {
    attrs.iter().filter(|a| !a.name.starts_with('\0')).count()
}

impl FileWriter {
    /// Keep the attributes of the dataset or group at `path` in **dense
    /// storage**: a fractal heap with an index by name.
    ///
    /// By default attributes are messages in the object header, however many
    /// there are, and only an attribute that does not fit there (its message
    /// would exceed 64 KiB) moves the attributes of its object to dense storage
    /// by itself. An object with many attributes gains from dense storage too:
    /// a reader finds one of them without going through all others.
    ///
    /// Such an object has a version-2 object header, which needs HDF5 1.8 or
    /// later to read. Without any attribute this has no effect.
    ///
    /// `"/"` and `""` name the root group.
    ///
    /// ```no_run
    /// use oxih5::FileWriter;
    /// let path = std::env::temp_dir().join("many_attributes.h5");
    /// let mut w = FileWriter::new();
    /// w.write_dataset_f64("/x", &[1.0], &[1]).unwrap();
    /// w.set_dense_attributes("/x").unwrap();
    /// for i in 0..1000 {
    ///     w.write_i64_attr("/x", &format!("a{i}"), i).unwrap();
    /// }
    /// w.build(&path).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if `path` is malformed and
    /// `OxiH5Error::NotFound` if it names no dataset or group.
    pub fn set_dense_attributes(&mut self, path: &str) -> Result<&mut Self, OxiH5Error> {
        options_mut(&mut self.root, path)?.dense = true;
        Ok(self)
    }

    /// Record the order in which the attributes of the dataset or group at
    /// `path` were written.
    ///
    /// The object gets a version-2 object header, and more than eight
    /// attributes go to dense storage, both as in libhdf5. Overwriting an
    /// attribute keeps its place in the order.
    ///
    /// The order is recorded but not indexed; see
    /// [`Self::set_attribute_order_indexed`].
    ///
    /// # Errors
    ///
    /// As [`Self::set_dense_attributes`]; additionally `OxiH5Error::Format` if
    /// the object already has more than 65535 attributes, which is as far as the
    /// format can number them. Writing a further one fails likewise.
    pub fn set_track_attribute_order(&mut self, path: &str) -> Result<&mut Self, OxiH5Error> {
        let options = options_mut(&mut self.root, path)?;
        let before = *options;
        options.order_tracked = true;
        if count(attrs_mut(&mut self.root, path)?) > MAX_TRACKED_ATTRIBUTES {
            *options_mut(&mut self.root, path)? = before;
            return Err(too_many_tracked());
        }
        Ok(self)
    }

    /// Record the order of the attributes of the dataset or group at `path` and
    /// **index** them by it.
    ///
    /// This is what h5py's `track_order=True` asks libhdf5 for
    /// (`H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED`), and includes
    /// [`Self::set_track_attribute_order`].
    ///
    /// # Errors
    ///
    /// As [`Self::set_track_attribute_order`].
    pub fn set_attribute_order_indexed(&mut self, path: &str) -> Result<&mut Self, OxiH5Error> {
        self.set_track_attribute_order(path)?;
        options_mut(&mut self.root, path)?.order_indexed = true;
        Ok(self)
    }

    /// Refuse an attribute that the format cannot hold, before it is attached.
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the name is empty, has a NUL byte, which
    /// ends a name in the file, or does not fit its 16-bit length field, or if the object tracks the order of its attributes and has as
    /// many as can be numbered. A path that leads nowhere is an error as well.
    pub(super) fn check_new_attr(&mut self, path: &str, name: &str) -> Result<(), OxiH5Error> {
        if name.is_empty() || name.contains('\0') {
            return Err(OxiH5Error::Format(format!(
                "{name:?} is no possible attribute name"
            )));
        }
        if name.len() >= usize::from(u16::MAX) {
            return Err(OxiH5Error::Format(format!(
                "attribute name of {} bytes exceeds the 65534 that HDF5 can store",
                name.len()
            )));
        }
        let attrs = attrs_mut(&mut self.root, path)?;
        if attrs.len() >= MAX_TRACKED_ATTRIBUTES
            && count(attrs) >= MAX_TRACKED_ATTRIBUTES
            && !attrs.iter().any(|a| a.name == name)
        {
            let options = options_mut(&mut self.root, path)?;
            if options.order_tracked {
                return Err(too_many_tracked());
            }
        }
        Ok(())
    }
}
