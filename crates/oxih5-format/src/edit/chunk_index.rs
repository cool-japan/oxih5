//! Entering chunks into a dataset's chunk index, whatever kind it is.

use std::cmp::Ordering;

use super::btree_v1::ChunkTree;
use super::btree_v2::Tree;
use super::changes::Changes;
use super::extensible_array::ExtensibleArray;
use super::fixed_array::FixedArray;
use super::UNDEFINED;
use crate::btree_v2::ChunkRecord;
use crate::ea_index::{EaGeometry, ElementLocator};
use crate::fa_index::ChunkGrid;
use crate::limits::byte_len;
use crate::message::{parse_layout, LayoutInfo};
use oxih5_core::OxiH5Error;

/// The chunked dataset whose index is changed.
#[derive(Debug, Clone, Copy)]
pub struct ChunkIndexSite<'a> {
    /// Body of the data layout message.
    pub layout: &'a [u8],
    /// Current dimensions.
    pub dims: &'a [u64],
    /// Maximum dimensions, `u64::MAX` for unlimited ones.
    pub max_dims: Option<&'a [u64]>,
    /// Whether the dataset has filters.
    pub filtered: bool,
    /// The file's K for version-1 B-trees of chunks; nodes have up to 2K
    /// children.
    pub btree_k: u16,
}

/// What of the layout message the index depends on.
struct Parsed {
    /// Of a chunk, without the element size.
    chunk_dims: Vec<u64>,
    elem_size: u64,
    index_type: u8,
    address: u64,
    /// Where in the message the address is.
    address_at: usize,
    /// Parameters of the index, which come before the address.
    params: Vec<u8>,
}

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("chunk index: {what}"))
}

/// Compare records by the chunk positions at their end.
fn by_position(rank: usize) -> impl Fn(&[u8], &[u8]) -> Ordering {
    let position = move |r: &[u8]| -> Vec<u64> {
        r[r.len() - rank * 8..]
            .chunks_exact(8)
            .map(|c| c.iter().rev().fold(0, |acc, &b| (acc << 8) | u64::from(b)))
            .collect()
    };
    move |a, b| position(a).cmp(&position(b))
}

impl ChunkIndexSite<'_> {
    fn parse(&self) -> Result<Parsed, OxiH5Error> {
        let LayoutInfo::Chunked {
            data_address,
            mut chunk_dims,
            index_type,
            ..
        } = parse_layout(self.layout)?
        else {
            return Err(bad("the dataset is not chunked"));
        };
        let elem_size = chunk_dims.pop().unwrap_or(0);
        if chunk_dims.len() != self.dims.len() || elem_size == 0 {
            return Err(bad("the chunks have another rank than the dataset"));
        }
        // `parse_layout` has checked the lengths.
        let (params_at, address_at) = match self.layout[0] {
            1 | 2 => (8, 8),
            3 => (3, 3),
            _ => {
                let dims = usize::from(self.layout[3]) * usize::from(self.layout[4]);
                let params_at = 6 + dims;
                let len = match index_type {
                    1 => 1,
                    2 => 5,
                    3 => 6,
                    4 if self.layout[2] & 2 != 0 => 12,
                    _ => 0,
                };
                (params_at, params_at + len)
            }
        };
        Ok(Parsed {
            chunk_dims,
            elem_size,
            index_type,
            address: data_address,
            address_at,
            params: self.layout[params_at..address_at].to_vec(),
        })
    }

    /// Bytes of an unfiltered chunk.
    ///
    /// # Errors
    ///
    /// When the layout message is damaged.
    pub fn chunk_bytes(&self) -> Result<usize, OxiH5Error> {
        let p = self.parse()?;
        byte_len(&p.chunk_dims, 1).and_then(|n| byte_len(&[n as u64], p.elem_size as usize))
    }

    /// The grid of all chunks the maximum dimensions allow.
    fn grid(&self, p: &Parsed) -> Result<ChunkGrid, OxiH5Error> {
        ChunkGrid::new(&self.geometry(p))
    }

    fn geometry<'g>(&'g self, p: &'g Parsed) -> EaGeometry<'g> {
        EaGeometry {
            chunk_dims: &p.chunk_dims,
            dataset_dims: self.dims,
            max_dims: self.max_dims,
            chunk_bytes: 0,
        }
    }

    /// Bytes that all chunks take which the maximum dimensions allow, for a
    /// dataset without an index: they are in one block, reserved at once.
    ///
    /// # Errors
    ///
    /// When the layout message is damaged or the size overflows.
    pub fn implicit_bytes(&self) -> Result<Option<usize>, OxiH5Error> {
        let p = self.parse()?;
        if p.index_type != 5 {
            return Ok(None);
        }
        let count = self.grid(&p)?.count;
        byte_len(&[count], self.chunk_bytes()?).map(Some)
    }

    /// The address that the chunk at `offsets` must have in a dataset without
    /// an index, or `None` when the index can tell any address.
    ///
    /// # Errors
    ///
    /// When the layout message is damaged or the chunk is outside the maximum
    /// dimensions.
    pub fn implicit_address(&self, offsets: &[u64]) -> Result<Option<u64>, OxiH5Error> {
        let p = self.parse()?;
        if p.index_type != 5 || p.address == UNDEFINED {
            return Ok(None);
        }
        let number = self.grid(&p)?.index_of(offsets, &p.chunk_dims)?;
        number
            .checked_mul(self.chunk_bytes()? as u64)
            .and_then(|n| n.checked_add(p.address))
            .map(Some)
            .ok_or_else(|| bad("the address of a chunk overflows"))
    }

    /// Bytes of the size field in the elements of a new index.
    fn size_width(&self, chunk_bytes: usize) -> usize {
        if self.layout[0] > 4 {
            return 8;
        }
        let log2 = chunk_bytes.max(1).ilog2() as usize;
        (1 + (log2 + 8) / 8).min(8)
    }

    /// Enter `chunks`, new ones and ones that moved or changed their size, and
    /// return the new body of the layout message; its length stays the same.
    ///
    /// # Errors
    ///
    /// [`OxiH5Error::Format`] when the index is damaged, a chunk is outside the
    /// maximum dimensions, or its position is not a multiple of the chunk size.
    pub fn store(
        &self,
        changes: &mut Changes<'_>,
        chunks: &[ChunkRecord],
    ) -> Result<Vec<u8>, OxiH5Error> {
        let p = self.parse()?;
        let mut body = self.layout.to_vec();
        for chunk in chunks {
            let fits = chunk.offsets.len() == p.chunk_dims.len()
                && chunk
                    .offsets
                    .iter()
                    .zip(&p.chunk_dims)
                    .all(|(o, c)| o % c == 0);
            if !fits {
                return Err(bad(format!("no chunk is at {:?}", chunk.offsets)));
            }
        }
        if chunks.is_empty() {
            return Ok(body);
        }
        let chunk_bytes = self.chunk_bytes()?;
        let new_element = if self.filtered {
            12 + self.size_width(chunk_bytes)
        } else {
            8
        };
        let client = u8::from(self.filtered);
        let is_new = p.address == UNDEFINED;
        let address = match p.index_type {
            0 => {
                let tree = ChunkTree {
                    chunk_dims: &p.chunk_dims,
                    elem_size: p.elem_size,
                    capacity: usize::from(self.btree_k) * 2,
                };
                let mut root = p.address;
                for chunk in chunks {
                    root = tree.insert(changes, root, chunk)?;
                }
                root
            }
            1 => {
                let grid = self.grid(&p)?;
                let mut array = if is_new {
                    FixedArray::create(changes, client, new_element, p.params[0], grid.count)?
                } else {
                    FixedArray::open(changes, p.address)?
                };
                for chunk in chunks {
                    let index = grid.index_of(&chunk.offsets, &p.chunk_dims)?;
                    let element = element(chunk, array.element_size())?;
                    array.set(changes, index, &element)?;
                }
                array.address()
            }
            2 => {
                let locator = ElementLocator::new(&self.geometry(&p))?;
                let mut array = if is_new {
                    let params = p.params[..]
                        .try_into()
                        .map_err(|_| bad("extensible array without parameters"))?;
                    ExtensibleArray::create(changes, client, new_element, params)?
                } else {
                    ExtensibleArray::open(changes, p.address)?
                };
                for chunk in chunks {
                    let index = locator.index_of(&chunk.offsets)?;
                    let element = element(chunk, array.element_size())?;
                    array.set(changes, index, &element)?;
                }
                array.address()
            }
            3 => {
                let rank = p.chunk_dims.len();
                let mut tree = if is_new {
                    let n = &p.params;
                    let node_size = u32::from_le_bytes([n[0], n[1], n[2], n[3]]);
                    let record = u16::try_from(new_element + rank * 8)
                        .map_err(|_| bad("records too large"))?;
                    Tree::create(changes, 10 + client, node_size, record, n[4], n[5])?
                } else {
                    Tree::open(changes, p.address)?
                };
                let prefix = tree
                    .record_size()
                    .checked_sub(rank * 8)
                    .filter(|_| tree.kind() == 10 + client)
                    .ok_or_else(|| bad("the B-tree holds other records"))?;
                let compare = by_position(rank);
                for chunk in chunks {
                    let mut record = element(chunk, prefix)?;
                    for (offset, size) in chunk.offsets.iter().zip(&p.chunk_dims) {
                        record.extend_from_slice(&(offset / size).to_le_bytes());
                    }
                    tree.insert(changes, &record, &compare)?;
                }
                tree.address()
            }
            4 => {
                let [chunk] = chunks else {
                    return Err(bad("more than one chunk in a dataset of one"));
                };
                if chunk.offsets.iter().any(|&o| o != 0) {
                    return Err(bad(format!("no chunk is at {:?}", chunk.offsets)));
                }
                if p.params.len() == 12 {
                    let at = p.address_at - 12;
                    body[at..at + 8].copy_from_slice(&u64::from(chunk.size).to_le_bytes());
                    body[at + 8..at + 12].copy_from_slice(&chunk.filter_mask.to_le_bytes());
                }
                chunk.address
            }
            _ => {
                for chunk in chunks {
                    if self.implicit_address(&chunk.offsets)? != Some(chunk.address) {
                        return Err(bad("a chunk without an index cannot move"));
                    }
                }
                p.address
            }
        };
        body[p.address_at..p.address_at + 8].copy_from_slice(&address.to_le_bytes());
        Ok(body)
    }

    /// The layout message with this address of the index, or of the block of all
    /// chunks when there is no index.
    ///
    /// # Errors
    ///
    /// When the layout message is damaged.
    pub fn with_address(&self, address: u64) -> Result<Vec<u8>, OxiH5Error> {
        let at = self.parse()?.address_at;
        let mut body = self.layout.to_vec();
        body[at..at + 8].copy_from_slice(&address.to_le_bytes());
        Ok(body)
    }
}

/// `address [size mask]`, as the elements of all but the first kind of index
/// begin; with a size and a mask when `len` is over eight.
fn element(chunk: &ChunkRecord, len: usize) -> Result<Vec<u8>, OxiH5Error> {
    let mut out = chunk.address.to_le_bytes().to_vec();
    if len == 8 {
        return Ok(out);
    }
    let width = len
        .checked_sub(12)
        .filter(|w| (1..=8).contains(w))
        .ok_or_else(|| bad(format!("elements of {len} bytes")))?;
    let size = u64::from(chunk.size).to_le_bytes();
    if size[width..].iter().any(|&b| b != 0) {
        return Err(bad(format!(
            "a chunk of {} bytes needs more than {width} bytes for its size",
            chunk.size
        )));
    }
    out.extend_from_slice(&size[..width]);
    out.extend_from_slice(&chunk.filter_mask.to_le_bytes());
    Ok(out)
}
