//! Buffer allocation from sizes a file declares.
//!
//! The dimensions of a dataset are plain numbers in its header, so a damaged
//! or hostile file of a few kilobytes can ask for a buffer of terabytes.  Every
//! buffer whose size comes from such numbers is created here: the size is
//! computed without wrapping, compared with the caller's limit, and an
//! allocation the system refuses is an error rather than an abort.

use oxih5_core::OxiH5Error;

/// `product(dims) × elem_size` in bytes, or an error when it overflows.
///
/// A zero dimension makes the result zero whatever the other dimensions are.
pub fn byte_len(dims: &[u64], elem_size: usize) -> Result<usize, OxiH5Error> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(elem_size as u64, |acc, &d| acc.checked_mul(d))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            OxiH5Error::Format(format!(
                "a buffer of {dims:?} elements of {elem_size} bytes overflows"
            ))
        })
}

/// Refuse a buffer of `len` bytes that is over the caller's limit.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when `len` is over `max`.
pub fn check(len: usize, max: Option<usize>) -> Result<(), OxiH5Error> {
    match max {
        Some(max) if len > max => Err(OxiH5Error::Format(format!(
            "the file asks for a buffer of {len} bytes, over the read limit of {max}"
        ))),
        _ => Ok(()),
    }
}

/// Allocate `len` bytes tiled with `fill`, or zeroed without one.
///
/// `max` is the caller's limit in bytes; `None` leaves only what the system is
/// willing to allocate.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when `len` is over `max` or cannot be allocated.
pub fn alloc_filled(
    len: usize,
    fill: Option<&[u8]>,
    max: Option<usize>,
) -> Result<Vec<u8>, OxiH5Error> {
    check(len, max)?;
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|e| OxiH5Error::Format(format!("cannot allocate {len} bytes: {e}")))?;

    match fill.filter(|f| f.iter().any(|&b| b != 0)) {
        Some(pattern) => {
            buf.extend_from_slice(&pattern[..pattern.len().min(len)]);
            // Copy what is already there; the length stays a whole number of
            // patterns until the final, possibly shorter, copy.
            while buf.len() < len {
                let n = buf.len().min(len - buf.len());
                buf.extend_from_within(..n);
            }
            Ok(buf)
        }
        None => {
            // The reservation above only proves that the size is available.
            // `vec![0; len]` asks for zeroed pages, which the system hands out
            // lazily, whereas writing zeros into `buf` would touch every page
            // of a mostly empty dataset.
            drop(std::hint::black_box(buf));
            Ok(vec![0u8; len])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_len_is_exact_or_an_error() {
        assert_eq!(byte_len(&[2, 3], 4).expect("fits"), 24);
        assert_eq!(byte_len(&[], 4).expect("scalar"), 4);
        assert_eq!(byte_len(&[1 << 40, 0, 1 << 40], 8).expect("empty"), 0);
        assert!(byte_len(&[1 << 40, 1 << 40], 1).is_err());
        assert!(byte_len(&[1 << 62], 8).is_err());
    }

    #[test]
    fn alloc_filled_tiles_the_pattern() {
        assert_eq!(
            alloc_filled(5, Some(&[1, 2]), None).expect("small"),
            [1, 2, 1, 2, 1]
        );
        let long = alloc_filled(1000, Some(&[1, 2, 3]), None).expect("small");
        assert!(long
            .iter()
            .zip([1, 2, 3].iter().cycle())
            .all(|(a, b)| a == b));
        assert_eq!(long.len(), 1000);
        assert_eq!(alloc_filled(3, None, None).expect("small"), [0, 0, 0]);
        assert_eq!(alloc_filled(3, Some(&[0]), None).expect("small"), [0; 3]);
        assert_eq!(alloc_filled(2, Some(&[]), None).expect("small"), [0; 2]);
    }

    #[test]
    fn alloc_filled_reports_what_it_cannot_do() {
        let err = alloc_filled(11, None, Some(10)).expect_err("over the limit");
        assert!(format!("{err}").contains("read limit of 10"), "{err}");
        assert!(alloc_filled(10, None, Some(10)).is_ok());
        assert!(alloc_filled(usize::MAX, None, None).is_err());
    }
}
