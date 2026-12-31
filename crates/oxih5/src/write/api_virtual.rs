//! `FileWriter::create_virtual_dataset`: datasets whose data is elsewhere.

use oxih5_core::{Dtype, OxiH5Error};
use oxih5_format::checksum::metadata_checksum;
use oxih5_format::values::RegionSelection;
use oxih5_format::vds::{VdsEntry, VdsSelection, UNLIMITED};
use oxih5_format::DimSelection;

use super::api_values::{about, MAX_RANK};
use super::dtype::encode_dtype;
use super::refs::ValueRefs;
use super::selection;
use super::tree::{dataset_mut, MaxShape, Storage};
use super::FileWriter;

impl FileWriter {
    /// Create a virtual dataset, which shows parts of other datasets as one.
    ///
    /// Every entry of `sources` names a dataset, what to take from it, and
    /// where that is in the virtual dataset. The elements are paired in
    /// row-major order, and numbers are converted to `dtype` where it differs. A
    /// `source_file` of `"."` is the file itself; other relative names start at
    /// its directory. What no source covers, or a source that is missing, reads
    /// as the fill value (zero, or as `set_fill_value_*` says).
    ///
    /// The sources need not exist yet. Reading takes HDF5 1.10 or later, or
    /// this crate.
    ///
    /// A selection can go on without an end, for sources that grow: a count or
    /// block of [`VDS_UNLIMITED`](crate::VDS_UNLIMITED) in one dimension, in
    /// both selections. The virtual dataset has no maximum in that dimension
    /// then, unless [`set_max_shape`](Self::set_max_shape) gives it one; HDF5
    /// programs cannot open the dataset once its sources need more than that. Or only
    /// the count of the virtual selection is unlimited, and `%b` in the name of
    /// the source file or dataset stands for the number of the block; every such
    /// source has to have as many elements as a block.
    ///
    /// With a source selection of blocks without an end, HDF5 programs cannot
    /// read the dataset while the source ends inside the first block; this crate
    /// gives the part that is there.
    ///
    /// A percent sign in a name is written `%%`.
    ///
    /// ```
    /// use oxih5::{DimSelection, Dtype, FileWriter, Hyperslab, VdsEntry, VdsSelection};
    ///
    /// let mut w = FileWriter::new();
    /// w.write_dataset_f64("day1", &[1.0, 2.0, 3.0], &[3])?;
    /// w.write_dataset_f64("day2", &[4.0, 5.0, 6.0], &[3])?;
    /// let sources: Vec<VdsEntry> = (0..2)
    ///     .map(|day| VdsEntry {
    ///         source_file: ".".into(),
    ///         source_dataset: format!("/day{}", day + 1),
    ///         source_selection: VdsSelection::All,
    ///         virtual_selection: VdsSelection::Hyperslab(Hyperslab {
    ///             dims: vec![
    ///                 DimSelection { start: day, stride: 1, count: 1, block: 1 },
    ///                 DimSelection { start: 0, stride: 1, count: 1, block: 3 },
    ///             ],
    ///         }),
    ///     })
    ///     .collect();
    /// let float = Dtype::Float { size: 8, order: oxih5::ByteOrder::Little };
    /// w.create_virtual_dataset("days", &float, &[2, 3], &sources)?;
    ///
    /// # let path = std::env::temp_dir().join("oxih5_doctest_virtual.h5");
    /// w.build(&path)?;
    /// assert_eq!(
    ///     oxih5::open(&path)?.dataset("days")?.as_f64()?,
    ///     [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    /// );
    /// # std::fs::remove_file(&path)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `OxiH5Error::Format` if the datatype cannot be described in HDF5,
    /// if the shape is empty or has more than 32 dimensions, if a name is empty
    /// or has a NUL byte or a `%` that is neither `%%` nor `%b`, if a selection does not fit the shape, is a list of
    /// points (which HDF5 does not allow here) or has overlapping blocks, if
    /// the two selections of an entry have different numbers of elements, or if
    /// `path` is malformed or taken.
    pub fn create_virtual_dataset(
        &mut self,
        path: &str,
        dtype: &Dtype,
        shape: &[usize],
        sources: &[VdsEntry],
    ) -> Result<&mut Self, OxiH5Error> {
        let what = format!("virtual dataset '{path}'");
        let refuse = |why: String| OxiH5Error::Format(format!("{what}: {why}"));
        if shape.is_empty() || shape.len() > MAX_RANK {
            return Err(refuse(format!(
                "{} dimensions, not 1 to {MAX_RANK}",
                shape.len()
            )));
        }
        if shape.iter().any(|&n| n as u128 > LARGEST) {
            return Err(refuse(format!("the shape {shape:?} is too large")));
        }
        let encoded = encode_dtype(dtype).map_err(|e| about(&what, e))?;
        let mapping = encode_mapping(shape, sources).map_err(refuse)?;
        self.add_value_dataset(
            path,
            dtype,
            encoded,
            shape,
            Vec::new(),
            ValueRefs::default(),
        )?;
        // Such a dataset is as large as its sources make it.
        let endless = |d: usize| {
            sources
                .iter()
                .any(|s| matches!(s.virtual_selection.unlimited(), Some((at, _)) if at == d))
        };
        let max: Vec<Option<usize>> = shape
            .iter()
            .enumerate()
            .map(|(d, &n)| (!endless(d)).then_some(n))
            .collect();
        dataset_mut(&mut self.root, path)?.storage = Storage::Virtual {
            mapping,
            max_shape: if max.contains(&None) {
                MaxShape::Explicit(max)
            } else {
                MaxShape::Fixed
            },
        };
        Ok(self)
    }
}

/// The global heap object that lists the sources of a virtual dataset.
fn encode_mapping(shape: &[usize], sources: &[VdsEntry]) -> Result<Vec<u8>, String> {
    let mut out = vec![0]; // version
    out.extend_from_slice(&(sources.len() as u64).to_le_bytes());
    for (i, source) in sources.iter().enumerate() {
        encode_source(&mut out, shape, source).map_err(|e| format!("source {i}: {e}"))?;
    }
    let checksum = metadata_checksum(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Ok(out)
}

fn encode_source(out: &mut Vec<u8>, shape: &[usize], source: &VdsEntry) -> Result<(), String> {
    let file = match source.source_file.as_str() {
        "" => ".",
        name => name,
    };
    if source.source_dataset.is_empty() {
        return Err("no dataset is named".into());
    }
    let mut numbered = false;
    for name in [file, &source.source_dataset] {
        if name.contains('\0') {
            return Err(format!("the name {name:?} has a NUL byte"));
        }
        numbered |= is_numbered(name)?;
        out.extend_from_slice(name.as_bytes());
        out.push(0);
    }

    let from = size(&source.source_selection)?;
    let to = match size(&source.virtual_selection)? {
        Size::Whole => Size::Elements(
            shape
                .iter()
                .try_fold(1u128, |all, &n| all.checked_mul(n as u128))
                .ok_or("the shape is too large")?,
        ),
        size => size,
    };
    check_extent(&source.virtual_selection, shape)?;
    if let (true, Size::Whole | Size::Elements(_), Size::Endless(_)) = (numbered, from, to) {
        // Every block has a source of its own.
        let block = block_size(&source.virtual_selection)
            .ok_or("a numbered source needs blocks of a limited size")?;
        if from != Size::Whole && from != Size::Elements(block) {
            return Err(format!(
                "the selections do not match: {from} in each source, {block} in a block of the \
                 virtual dataset"
            ));
        }
        encode_selection(out, &source.source_selection)?;
        return encode_selection(out, &source.virtual_selection);
    }
    if numbered {
        return Err(
            "%b in a name needs an unlimited virtual selection and a limited source".into(),
        );
    }
    let agree = match (from, to) {
        (Size::Whole, Size::Endless(_)) => false,
        (Size::Whole, _) => true,
        (from, to) => from == to,
    };
    if !agree {
        return Err(format!(
            "the selections do not match: {from} in the source, {to} in the virtual dataset"
        ));
    }
    encode_selection(out, &source.source_selection)?;
    encode_selection(out, &source.virtual_selection)
}

/// Whether the number of a block is to be put into a name.
fn is_numbered(name: &str) -> Result<bool, String> {
    let mut numbered = false;
    let mut rest = name;
    while let Some(at) = rest.find('%') {
        match rest.as_bytes().get(at + 1) {
            Some(b'%') => {}
            Some(b'b') => numbered = true,
            _ => {
                return Err(format!(
                    "a single '%' in the name {name:?}; it is written '%%'"
                ))
            }
        }
        rest = &rest[at + 2..];
    }
    Ok(numbered)
}

/// Elements in one of the endlessly many blocks of a selection, `None` when it
/// is one block without an end.
fn block_size(selection: &VdsSelection) -> Option<u128> {
    let VdsSelection::Hyperslab(h) = selection else {
        return None;
    };
    h.dims.iter().try_fold(1u128, |all, d| {
        let count = if d.count == UNLIMITED { 1 } else { d.count };
        if d.block == UNLIMITED {
            return None;
        }
        all.checked_mul(u128::from(count) * u128::from(d.block))
    })
}

/// How much a selection selects.
#[derive(Clone, Copy, PartialEq)]
enum Size {
    /// All of a dataset, however large it is.
    Whole,
    Elements(u128),
    /// This many for each position in a dimension without an end.
    Endless(u128),
}

impl std::fmt::Display for Size {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Size::Whole => write!(f, "everything"),
            Size::Elements(n) => write!(f, "{n} elements"),
            Size::Endless(n) => write!(f, "{n} elements times an unlimited number"),
        }
    }
}

/// Check a selection on its own, and count what it selects.
fn size(selection: &VdsSelection) -> Result<Size, String> {
    let overflow = || "a selection is too large".to_string();
    match selection {
        VdsSelection::None => Ok(Size::Elements(0)),
        VdsSelection::All => Ok(Size::Whole),
        VdsSelection::Points(_) => Err("HDF5 has no point selections in virtual datasets".into()),
        VdsSelection::Hyperslab(h) => {
            if h.dims.is_empty() || h.dims.len() > MAX_RANK {
                return Err(format!("a selection in {} dimensions", h.dims.len()));
            }
            let (mut elements, mut endless) = (1u128, false);
            for d in &h.dims {
                check_dimension(d)?;
                if d.count == UNLIMITED || d.block == UNLIMITED {
                    if endless {
                        return Err("a selection is unlimited in two dimensions".into());
                    }
                    endless = true;
                } else {
                    elements = elements
                        .checked_mul(u128::from(d.count) * u128::from(d.block))
                        .ok_or_else(overflow)?;
                }
            }
            Ok(if endless {
                Size::Endless(elements)
            } else {
                Size::Elements(elements)
            })
        }
        VdsSelection::Blocks(blocks) => {
            let rank = blocks.first().map_or(0, |(first, _)| first.len());
            if rank == 0 || rank > MAX_RANK {
                return Err("a list of blocks needs a block, of 1 to 32 dimensions".into());
            }
            let mut elements = 0u128;
            for (i, (first, last)) in blocks.iter().enumerate() {
                if first.len() != rank
                    || last.len() != rank
                    || first.iter().zip(last).any(|(a, b)| a > b)
                {
                    return Err(format!("block {i} from {first:?} to {last:?}"));
                }
                let volume = first
                    .iter()
                    .zip(last)
                    .try_fold(1u128, |n, (a, b)| n.checked_mul(u128::from(b - a) + 1));
                elements = volume
                    .and_then(|v| elements.checked_add(v))
                    .ok_or_else(overflow)?;
            }
            check_disjoint(blocks)?;
            Ok(Size::Elements(elements))
        }
    }
}

/// Sizes are signed numbers in many places of libhdf5.
const LARGEST: u128 = i64::MAX as u128;

fn check_dimension(d: &DimSelection) -> Result<(), String> {
    let wrong = |why: &str| {
        Err(format!(
            "{why}: start {}, stride {}, count {}, block {}",
            d.start, d.stride, d.count, d.block
        ))
    };
    if d.count == 0 || d.block == 0 || d.stride == 0 {
        return wrong("a stride, count or block of 0");
    }
    if d.start == UNLIMITED || d.stride == UNLIMITED {
        return wrong("only a count or a block can be unlimited");
    }
    if d.count > 1 && d.block > d.stride {
        return wrong("blocks overlap");
    }
    let limited = |n: u64| if n == UNLIMITED { 1 } else { u128::from(n) };
    let end =
        u128::from(d.start) + (limited(d.count) - 1) * u128::from(d.stride) + limited(d.block);
    if end > LARGEST {
        return wrong("beyond the largest dataset");
    }
    Ok(())
}

/// Refuse blocks with common elements: libhdf5 would select those once, and
/// then the numbers of elements differ.
fn check_disjoint(blocks: &[(Vec<u64>, Vec<u64>)]) -> Result<(), String> {
    // In the order of their first coordinate, a block only has to be compared
    // with those that begin before it ends.
    let mut order: Vec<_> = blocks.iter().collect();
    order.sort();
    for (i, a) in order.iter().enumerate() {
        for b in order[i + 1..].iter().take_while(|b| b.0[0] <= a.1[0]) {
            let common = |d: usize| a.0[d] <= b.1[d] && b.0[d] <= a.1[d];
            if (0..a.0.len()).all(common) {
                return Err(format!("blocks overlap: {a:?} and {b:?}"));
            }
        }
    }
    Ok(())
}

/// Check that a selection is inside the virtual dataset.
fn check_extent(selection: &VdsSelection, shape: &[usize]) -> Result<(), String> {
    let ends: Vec<Option<u128>> = match selection {
        VdsSelection::Hyperslab(h) => h
            .dims
            .iter()
            .map(|d| {
                let endless = d.count == UNLIMITED || d.block == UNLIMITED;
                (!endless).then(|| {
                    u128::from(d.start)
                        + u128::from(d.count - 1) * u128::from(d.stride)
                        + u128::from(d.block)
                })
            })
            .collect(),
        _ => match selection.bounds() {
            Some(ends) => ends.into_iter().map(|e| Some(u128::from(e))).collect(),
            None => return Ok(()),
        },
    };
    let inside = |(end, &n): (&Option<u128>, &usize)| end.map_or(true, |end| end <= n as u128);
    if ends.len() == shape.len() && ends.iter().zip(shape).all(inside) {
        Ok(())
    } else {
        Err(format!(
            "the virtual selection {selection:?} is not in the shape {shape:?}"
        ))
    }
}

fn encode_selection(out: &mut Vec<u8>, selection: &VdsSelection) -> Result<(), String> {
    match selection {
        VdsSelection::Hyperslab(h) => selection::push_regular(
            out,
            h.dims.iter().map(|d| [d.start, d.stride, d.count, d.block]),
        ),
        VdsSelection::Blocks(blocks) => {
            let rank = blocks.first().map_or(0, |(first, _)| first.len());
            let corners: Vec<u64> = blocks
                .iter()
                .flat_map(|(a, b)| [a, b])
                .flatten()
                .copied()
                .collect();
            out.extend(selection::encode_blocks(rank, &corners)?);
            Ok(())
        }
        // These need no shape.
        VdsSelection::None => {
            out.extend(selection::encode(&RegionSelection::None, &[])?);
            Ok(())
        }
        VdsSelection::All => {
            out.extend(selection::encode(&RegionSelection::All, &[])?);
            Ok(())
        }
        VdsSelection::Points(_) => Err("a list of points".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxih5_format::vds::parse_vds_block;
    use oxih5_format::Hyperslab;

    fn grid(dims: &[[u64; 4]]) -> VdsSelection {
        let dims = dims
            .iter()
            .map(|&[start, stride, count, block]| DimSelection {
                start,
                stride,
                count,
                block,
            });
        VdsSelection::Hyperslab(Hyperslab {
            dims: dims.collect(),
        })
    }

    fn entry(from: VdsSelection, to: VdsSelection) -> VdsEntry {
        VdsEntry {
            source_file: String::new(),
            source_dataset: "d".into(),
            source_selection: from,
            virtual_selection: to,
        }
    }

    #[test]
    fn mappings_come_back_from_the_parser() {
        let sources = [
            entry(VdsSelection::All, grid(&[[0, 2, 3, 1], [1, 1, 1, 4]])),
            entry(
                VdsSelection::Blocks(vec![(vec![0], vec![3]), (vec![1 << 40], vec![1 << 40])]),
                VdsSelection::Blocks(vec![(vec![0, 0], vec![0, 0]), (vec![1, 1], vec![1, 4])]),
            ),
            entry(VdsSelection::None, VdsSelection::None),
            entry(
                grid(&[[0, 1, 1, UNLIMITED]]),
                grid(&[[3, 4, UNLIMITED, 2], [0, 1, 1, 1]]),
            ),
        ];
        let block = encode_mapping(&[6, 5], &sources).expect("encode");
        let back = parse_vds_block(&block, 8).expect("parse").entries;
        assert_eq!(back.len(), sources.len());
        for (a, b) in back.iter().zip(&sources) {
            assert_eq!(a.source_file, ".");
            assert_eq!(a.source_dataset, b.source_dataset);
            assert_eq!(a.source_selection, b.source_selection);
            assert_eq!(a.virtual_selection, b.virtual_selection);
        }
    }

    #[test]
    fn mappings_that_cannot_work_are_refused() {
        let all = || VdsSelection::All;
        let endless = || grid(&[[0, 1, UNLIMITED, 1], [0, 1, 1, 5]]);
        for (from, to, want) in [
            (
                all(),
                grid(&[[0, 1, 1, 7], [0, 1, 1, 1]]),
                "not in the shape",
            ),
            (all(), grid(&[[0, 1, 1, 1]]), "not in the shape"),
            (
                all(),
                grid(&[[u64::MAX - 1, 1, 1, 7], [0, 1, 1, 1]]),
                "beyond the largest",
            ),
            (all(), grid(&[[0, 1, 2, 2], [0, 1, 1, 1]]), "overlap"),
            (all(), grid(&[[0, 1, 0, 1], [0, 1, 1, 1]]), "of 0"),
            (all(), grid(&[]), "0 dimensions"),
            (
                all(),
                grid(&[[0, 1, UNLIMITED, 1], [0, 1, 1, UNLIMITED]]),
                "two dimensions",
            ),
            (all(), endless(), "do not match"),
            (grid(&[[0, 1, 1, 5]]), endless(), "do not match"),
            (grid(&[[0, 1, 1, UNLIMITED]]), endless(), "do not match"),
            (grid(&[[0, 1, 1, UNLIMITED]]), all(), "do not match"),
            (
                grid(&[[0, 1, 1, 29]]),
                all(),
                "29 elements in the source, 30",
            ),
            (all(), VdsSelection::Points(vec![vec![0, 0]]), "no point"),
            (all(), VdsSelection::Blocks(vec![]), "needs a block"),
            (
                all(),
                VdsSelection::Blocks(vec![(vec![1, 1], vec![0, 1])]),
                "block 0",
            ),
            (
                all(),
                VdsSelection::Blocks(vec![
                    (vec![2, 2], vec![3, 3]),
                    (vec![0, 0], vec![2, 1]),
                    (vec![1, 1], vec![2, 2]),
                ]),
                "overlap",
            ),
            (
                all(),
                VdsSelection::Blocks(vec![(vec![0, 0], vec![0, 5])]),
                "not in the shape",
            ),
        ] {
            let what = format!("{from:?} to {to:?}");
            let error = encode_mapping(&[6, 5], &[entry(from, to)]).expect_err(&what);
            assert!(error.contains(want), "{what}: {error}");
        }
        let mut numbered = entry(all(), endless());
        numbered.source_file = "part%b.h5".into();
        assert!(encode_mapping(&[6, 5], &[numbered.clone()]).is_ok());
        for (from, to, ok) in [
            (grid(&[[0, 1, 1, 5]]), endless(), true),
            (grid(&[[0, 1, 1, 6]]), endless(), false),
            (all(), grid(&[[0, 1, 1, UNLIMITED], [0, 1, 1, 5]]), false),
            (all(), grid(&[[0, 1, 1, 1], [0, 1, 1, 5]]), false),
            (grid(&[[0, 1, 1, UNLIMITED]]), endless(), false),
        ] {
            let mut entry = entry(from, to);
            entry.source_file = "part%b.h5".into();
            assert_eq!(encode_mapping(&[6, 5], &[entry]).is_ok(), ok);
        }
        for (name, ok) in [
            ("100%%.h5", true),
            ("100%.h5", false),
            ("%", false),
            ("a%%b", true),
        ] {
            let mut entry = entry(all(), all());
            entry.source_file = name.into();
            assert_eq!(encode_mapping(&[6, 5], &[entry]).is_ok(), ok, "{name}");
        }
        numbered.source_dataset = "a\0b".into();
        assert!(encode_mapping(&[6, 5], &[numbered.clone()]).is_err());
        numbered.source_dataset.clear();
        assert!(encode_mapping(&[6, 5], &[numbered]).is_err());
    }
}
