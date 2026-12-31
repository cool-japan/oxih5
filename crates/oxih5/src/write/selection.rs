//! Dataspace selections as region references and virtual datasets store them.
//!
//! A region reference is a global heap ID; the object it names holds the
//! address of the dataset and then the selection, in the form
//! `H5S_SELECT_SERIALIZE` writes:
//!
//! ```text
//! none, all        type  1  0  0                                        (u32)
//! points v1        1  1  0  length  rank  count  coordinates…           (u32)
//! points v2        1  2 (u32)  8 (u8)  rank (u32)  count  coordinates…  (u64)
//! hyperslab v1     2  1  0  length  rank  blocks  [first… last…]…       (u32)
//! hyperslab v2     2  2 (u32)  1 (u8)  length  rank (u32)
//!                  [start stride count block]…                          (u64)
//! hyperslab v3     2  3 (u32)  0  8 (u8)  rank (u32)
//!                  blocks  [first… last…]…                              (u64)
//! ```
//!
//! Version 1 is what every libhdf5 reads, and is used whenever the coordinates
//! fit 32 bits.  Above that libhdf5 writes the version-2 forms; version 2 of a
//! hyperslab is one regular grid, so several blocks need version 3.

use oxih5_format::values::RegionSelection;

/// `H5S_sel_type` codes.
const SEL_NONE: u32 = 0;
const SEL_POINTS: u32 = 1;
const SEL_HYPERSLABS: u32 = 2;
const SEL_ALL: u32 = 3;

/// Check what can be checked before the dataset is known.
///
/// # Errors
///
/// Says what is wrong with the selection.
pub(super) fn check(selection: &RegionSelection) -> Result<(), String> {
    match selection {
        RegionSelection::All | RegionSelection::None => Ok(()),
        RegionSelection::Points(points) => {
            let rank = points.first().map_or(0, Vec::len);
            if rank == 0 {
                return Err(
                    "a point selection needs at least one point with coordinates; \
                            RegionSelection::None selects nothing"
                        .to_string(),
                );
            }
            match points.iter().position(|p| p.len() != rank) {
                Some(at) => Err(format!(
                    "point {at} has {} coordinates, the ones before it {rank}",
                    points[at].len()
                )),
                None => Ok(()),
            }
        }
        RegionSelection::Hyperslab(slabs) => {
            if slabs.is_empty() {
                return Err("a hyperslab selection needs at least one block; \
                            RegionSelection::None selects nothing"
                    .to_string());
            }
            match slabs.iter().find(|(_, count)| *count == 0) {
                Some((start, _)) => Err(format!(
                    "a hyperslab block selects 0 elements from {start} on"
                )),
                None => Ok(()),
            }
        }
    }
}

/// Encode a selection of elements of a dataset of the given shape.
///
/// # Errors
///
/// Says why the selection does not fit the dataset.
pub(super) fn encode(selection: &RegionSelection, shape: &[usize]) -> Result<Vec<u8>, String> {
    check(selection)?;
    let rank = shape.len();
    match selection {
        RegionSelection::All => Ok(words(&[SEL_ALL, 1, 0, 0])),
        RegionSelection::None => Ok(words(&[SEL_NONE, 1, 0, 0])),
        RegionSelection::Points(points) => {
            for point in points {
                if point.len() != rank || point.iter().zip(shape).any(|(&c, &n)| c >= n as u64) {
                    return Err(format!("point {point:?} is not in the shape {shape:?}"));
                }
            }
            let coordinates: Vec<u64> = points.iter().flatten().copied().collect();
            let count = points.len() as u64;
            if fits_u32(&coordinates) && u32::try_from(count).is_ok() {
                version_1(SEL_POINTS, rank, count, &coordinates)
            } else {
                let mut out = words(&[SEL_POINTS, 2]);
                out.push(8);
                out.extend_from_slice(&rank_field(rank)?.to_le_bytes());
                push_u64s(&mut out, &[count]);
                push_u64s(&mut out, &coordinates);
                Ok(out)
            }
        }
        RegionSelection::Hyperslab(slabs) => {
            if rank == 0 || slabs.len() % rank != 0 {
                return Err(format!(
                    "{} (start, count) pairs are not a whole number of blocks of a dataset \
                     of rank {rank}",
                    slabs.len()
                ));
            }
            let mut corners = Vec::with_capacity(slabs.len() * 2);
            for block in slabs.chunks(rank) {
                for (&(start, count), &extent) in block.iter().zip(shape) {
                    let end = start.checked_add(count);
                    if !end.is_some_and(|end| end <= extent as u64) {
                        return Err(format!("block {block:?} is not in the shape {shape:?}"));
                    }
                }
                corners.extend(block.iter().map(|(start, _)| *start));
                corners.extend(block.iter().map(|(start, count)| start + (count - 1)));
            }
            if slabs.len() > rank || fits_u32(&corners) {
                encode_blocks(rank, &corners)
            } else {
                let mut out = Vec::new();
                push_regular(&mut out, slabs.iter().map(|&(start, n)| [start, 1, 1, n]))?;
                Ok(out)
            }
        }
    }
}

/// Encode blocks, given by the coordinates of the first element of a block, of
/// its last one, of the first of the next, and so on.
///
/// # Errors
///
/// Says that the selection is too large.
pub(super) fn encode_blocks(rank: usize, corners: &[u64]) -> Result<Vec<u8>, String> {
    let blocks = (corners.len() / (2 * rank).max(1)) as u64;
    if fits_u32(corners) && u32::try_from(blocks).is_ok() {
        return version_1(SEL_HYPERSLABS, rank, blocks, corners);
    }
    let mut out = words(&[SEL_HYPERSLABS, 3]);
    out.extend_from_slice(&[0, 8]); // not regular, 8-byte numbers
    out.extend_from_slice(&rank_field(rank)?.to_le_bytes());
    push_u64s(&mut out, &[blocks]);
    push_u64s(&mut out, corners);
    Ok(out)
}

/// Encode a regular grid: start, stride, count and block of each dimension.
///
/// # Errors
///
/// Says that there are too many dimensions.
pub(super) fn push_regular(
    out: &mut Vec<u8>,
    dims: impl ExactSizeIterator<Item = [u64; 4]>,
) -> Result<(), String> {
    let rank = rank_field(dims.len())?;
    out.extend(words(&[SEL_HYPERSLABS, 2]));
    out.push(1); // regular
    out.extend(words(&[4 + 32 * rank, rank]));
    for dim in dims {
        push_u64s(out, &dim);
    }
    Ok(())
}

/// The version-1 form of points and hyperslabs, which differ only in the type.
fn version_1(kind: u32, rank: usize, count: u64, numbers: &[u64]) -> Result<Vec<u8>, String> {
    let too_large = |_| "the selection is too large".to_string();
    let count = u32::try_from(count).map_err(too_large)?;
    // Everything after the length field: rank, count, numbers.
    let length = u32::try_from(8 + numbers.len() * 4).map_err(too_large)?;
    let mut out = words(&[kind, 1, 0, length, rank_field(rank)?, count]);
    for &number in numbers {
        out.extend_from_slice(&u32::try_from(number).map_err(too_large)?.to_le_bytes());
    }
    Ok(out)
}

/// The rank as its 32-bit field.
fn rank_field(rank: usize) -> Result<u32, String> {
    u32::try_from(rank).map_err(|_| format!("a dataset of rank {rank}"))
}

fn fits_u32(numbers: &[u64]) -> bool {
    // libhdf5 keeps the all-ones pattern for "unlimited".
    numbers.iter().all(|&n| n < u64::from(u32::MAX))
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn push_u64s(out: &mut Vec<u8>, values: &[u64]) {
    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Selections of a 4 × 6 dataset, as libhdf5 2.0.0 wrote them.
    #[test]
    fn small_selections_match_libhdf5() {
        let encoded = |sel| encode(&sel, &[4, 6]).expect("encode");
        assert_eq!(
            encoded(RegionSelection::Hyperslab(vec![(1, 2), (2, 2)])),
            words(&[2, 1, 0, 24, 2, 1, 1, 2, 2, 3])
        );
        assert_eq!(
            encoded(RegionSelection::Points(vec![vec![0, 1], vec![3, 5]])),
            words(&[1, 1, 0, 24, 2, 2, 0, 1, 3, 5])
        );
        assert_eq!(
            encoded(RegionSelection::Hyperslab(vec![
                (0, 1),
                (0, 2),
                (0, 1),
                (3, 2),
                (2, 1),
                (0, 2),
                (2, 1),
                (3, 2),
            ])),
            words(&[2, 1, 0, 72, 2, 4, 0, 0, 0, 1, 0, 3, 0, 4, 2, 0, 2, 1, 2, 3, 2, 4])
        );
        assert_eq!(encoded(RegionSelection::All), words(&[3, 1, 0, 0]));
        assert_eq!(encoded(RegionSelection::None), words(&[0, 1, 0, 0]));
    }

    /// Past 32 bits: the first two as `H5Sencode` of libhdf5 2.0.0 writes them,
    /// the version-3 form as its `H5Sdecode` reads it.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn large_coordinates_match_libhdf5() {
        let extent = 1usize << 33;
        let shape = [extent, 8];
        let big = extent as u64;

        let mut want = words(&[1, 2]);
        want.push(8);
        want.extend(words(&[2]));
        push_u64s(&mut want, &[2, 1, 2, big - 1, 3]);
        let points = RegionSelection::Points(vec![vec![1, 2], vec![big - 1, 3]]);
        assert_eq!(encode(&points, &shape).expect("points"), want);

        let mut want = words(&[2, 2]);
        want.push(1);
        want.extend(words(&[0x44, 2]));
        push_u64s(&mut want, &[big - 4, 1, 1, 2, 1, 1, 1, 3]);
        let block = RegionSelection::Hyperslab(vec![(big - 4, 2), (1, 3)]);
        assert_eq!(encode(&block, &shape).expect("block"), want);

        let mut want = words(&[2, 3]);
        want.extend([0, 8]);
        want.extend(words(&[2]));
        push_u64s(&mut want, &[2, 0, 0, 0, 4, big - 4, 1, big - 3, 3]);
        let blocks = RegionSelection::Hyperslab(vec![(0, 1), (0, 5), (big - 4, 2), (1, 3)]);
        assert_eq!(encode(&blocks, &shape).expect("blocks"), want);
    }

    #[test]
    fn selections_outside_the_dataset_are_refused() {
        let refused = |sel, shape: &[usize]| encode(&sel, shape).expect_err("refused");
        for (sel, want) in [
            (RegionSelection::Points(vec![]), "at least one point"),
            (
                RegionSelection::Points(vec![vec![4, 0]]),
                "not in the shape",
            ),
            (RegionSelection::Points(vec![vec![1]]), "not in the shape"),
            (
                RegionSelection::Points(vec![vec![1, 1], vec![1]]),
                "point 1 has 1 coordinates",
            ),
            (RegionSelection::Hyperslab(vec![]), "at least one block"),
            (
                RegionSelection::Hyperslab(vec![(0, 1), (0, 0)]),
                "selects 0 elements",
            ),
            (RegionSelection::Hyperslab(vec![(0, 1)]), "whole number"),
            (
                RegionSelection::Hyperslab(vec![(0, 1), (3, 4)]),
                "not in the shape",
            ),
            (
                RegionSelection::Hyperslab(vec![(0, 1), (u64::MAX, 4)]),
                "not in the shape",
            ),
        ] {
            let message = refused(sel, &[4, 6]);
            assert!(message.contains(want), "{message}");
        }
        // A scalar dataset has nothing to take a part of.
        assert!(encode(&RegionSelection::Hyperslab(vec![(0, 1)]), &[]).is_err());
        assert!(encode(&RegionSelection::All, &[]).is_ok());
    }
}
