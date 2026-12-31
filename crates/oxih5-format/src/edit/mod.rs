//! Changing the structures of an existing file.
//!
//! [`Changes`] collects new blocks and overwritten bytes over a read-only view
//! of the file, so nothing is written until a change is complete. The other
//! modules use it to put chunks into a chunk index, messages into an object
//! header, and links and attributes where the object has them, in place, whatever
//! kind the file has.

mod attributes;
mod btree_v1;
mod btree_v2;
mod changes;
mod chunk_index;
mod dense;
mod extensible_array;
mod fixed_array;
mod fractal_heap;
mod group;
mod object_header;
mod symbol_table;

pub use attributes::set_attributes;
pub use changes::{Changes, FileChanges};
pub use chunk_index::ChunkIndexSite;
pub use group::{add_links, LinkTarget};
pub use object_header::{HeaderMessage, ObjectHeader};

/// The address of something that does not exist.
pub(crate) const UNDEFINED: u64 = u64::MAX;
