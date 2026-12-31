//! Internal read helpers shared by [`crate::File`] and [`crate::Group`].

pub(crate) use oxih5_format::attributes::read_attributes;
use oxih5_format::{header, message};

/// Extract (btree_address, heap_address) from the first SymbolTable message
/// (0x0011) found in `messages`.
pub(crate) fn find_symbol_table_addresses(messages: &[header::Message]) -> Option<(u64, u64)> {
    messages
        .iter()
        .filter(|m| m.msg_type == 0x0011)
        .find_map(|m| message::parse_symbol_table(&m.data).ok())
        .map(|st| (st.btree_address, st.heap_address))
}
