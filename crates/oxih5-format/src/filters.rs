use oxih5_core::{FilterInfo, FilterPipeline, OxiH5Error};

/// HDF5 standard filter identifiers (see the HDF5 "Registered Filters" list).
pub mod filter_id {
    /// Deflate / gzip (zlib-wrapped DEFLATE, RFC 1950/1951).
    pub const DEFLATE: u16 = 1;
    /// Shuffle (byte transpose).
    pub const SHUFFLE: u16 = 2;
    /// Fletcher-32 checksum.
    pub const FLETCHER32: u16 = 3;
    /// SZIP (needs the `szip` feature).
    pub const SZIP: u16 = 4;
    /// N-bit packing.
    pub const NBIT: u16 = 5;
    /// Scale + offset.
    pub const SCALEOFFSET: u16 = 6;
}

/// Decompress an HDF5 *deflate* (filter id 1) chunk.
///
/// HDF5's deflate filter stores a complete zlib stream (RFC 1950: 2-byte header,
/// raw DEFLATE body, 4-byte Adler-32 trailer).  Decompression is delegated to
/// the COOLJAPAN Pure-Rust [`oxiarc_deflate`] crate — never flate2 / miniz.
pub fn inflate_deflate(data: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
    oxiarc_deflate::zlib_decompress(data)
        .map_err(|e| OxiH5Error::Corrupted(format!("deflate filter: zlib inflate failed: {e}")))
}

/// Highest DEFLATE compression level accepted by [`oxiarc_deflate`]
/// (`0` = stored / no compression, `9` = maximum compression).
const MAX_DEFLATE_LEVEL: u8 = 9;

/// Compress a chunk into an HDF5 *deflate* (filter id 1) payload.
///
/// The exact inverse of [`inflate_deflate`]: the returned bytes form a complete
/// zlib stream (RFC 1950: 2-byte header, raw DEFLATE body, 4-byte Adler-32
/// trailer), which is what HDF5's deflate filter stores on disk.  Compression is
/// delegated to the COOLJAPAN Pure-Rust [`oxiarc_deflate`] crate — never
/// flate2 / miniz.
///
/// * `data`  – the chunk bytes to compress (after any earlier pipeline filters)
/// * `level` – zlib compression level, `0` (stored) through `9` (maximum);
///   HDF5 conventionally uses `6`, which is also the level recorded in the
///   filter pipeline message's client data.
///
/// # Errors
/// Returns [`OxiH5Error::Format`] if `level` is outside the `0..=9` range
/// accepted by [`oxiarc_deflate`], and [`OxiH5Error::Corrupted`] if the encoder
/// itself fails.
pub fn deflate_compress(data: &[u8], level: u8) -> Result<Vec<u8>, OxiH5Error> {
    if level > MAX_DEFLATE_LEVEL {
        return Err(OxiH5Error::Format(format!(
            "deflate filter: compression level {level} out of range (expected 0..={MAX_DEFLATE_LEVEL})"
        )));
    }
    oxiarc_deflate::zlib_compress(data, level)
        .map_err(|e| OxiH5Error::Corrupted(format!("deflate filter: zlib compress failed: {e}")))
}

/// Apply the inverse of an HDF5 filter pipeline to a single raw chunk.
///
/// On write, HDF5 applies filters in the order they appear in the pipeline
/// message; on read we must apply the inverse of each filter in **reverse**
/// order.  Filters whose bit is set in `filter_mask` were skipped for this
/// particular chunk and are therefore not reversed.
///
/// * `raw`         – the raw on-disk chunk bytes (after reading from the file)
/// * `pipeline`    – the dataset's filter pipeline (forward / write order)
/// * `filter_mask` – per-chunk bitmask; bit *i* set ⇒ filter *i* was disabled
/// * `elem_size`   – element size in bytes (needed by the shuffle filter)
///
/// Returns the fully decoded element bytes for the chunk.
pub fn apply_pipeline(
    raw: &[u8],
    pipeline: &FilterPipeline,
    filter_mask: u32,
    elem_size: usize,
) -> Result<Vec<u8>, OxiH5Error> {
    apply_pipeline_sized(raw, pipeline, filter_mask, elem_size, None)
}

/// Apply the inverse filter pipeline, additionally supplying the caller's known
/// decoded chunk size when available.
///
/// szip, whose chunks state their decoded length, and n-bit and scale-offset,
/// whose parameters state an element count, refuse to produce more than it.  The
/// other filters ignore `expected_out_len`. A chunk that has fewer bytes in the
/// end is an error.
/// [`apply_pipeline`] is the length-agnostic wrapper (`expected_out_len = None`).
pub fn apply_pipeline_sized(
    raw: &[u8],
    pipeline: &FilterPipeline,
    filter_mask: u32,
    elem_size: usize,
    expected_out_len: Option<usize>,
) -> Result<Vec<u8>, OxiH5Error> {
    let mut data = raw.to_vec();
    // Reverse order: the last filter applied on write is undone first on read.
    for (idx, filter) in pipeline.filters.iter().enumerate().rev() {
        // A set mask bit means this filter was skipped for this chunk.
        if idx < 32 && (filter_mask >> idx) & 1 == 1 {
            continue;
        }
        // What comes out here is what went in, so it has all that the filters
        // before this one added to the chunk.
        let added: usize = pipeline.filters[..idx].iter().map(most_added).sum();
        let limit = expected_out_len.map(|len| len.saturating_add(added));
        data = apply_one_inverse(&data, filter, elem_size, limit)?;
    }
    match expected_out_len {
        Some(len) if data.len() < len => Err(OxiH5Error::Format(format!(
            "a chunk of {len} bytes has only {} in the file",
            data.len()
        ))),
        _ => Ok(data),
    }
}

/// Bytes by which a filter can make a chunk larger.
fn most_added(filter: &FilterInfo) -> usize {
    match filter.id {
        filter_id::FLETCHER32 => 4,
        // A last byte that is begun.
        filter_id::NBIT => 1,
        // The header, and the same.
        filter_id::SCALEOFFSET => 22,
        _ => 0,
    }
}

/// Undo a single filter (the inverse transform used on read).
fn apply_one_inverse(
    data: &[u8],
    filter: &FilterInfo,
    elem_size: usize,
    expected_out_len: Option<usize>,
) -> Result<Vec<u8>, OxiH5Error> {
    match filter.id {
        filter_id::DEFLATE => inflate_deflate(data),
        filter_id::SHUFFLE => {
            // The shuffle filter's element size is the first client-data word
            // when present; fall back to the dataset element size otherwise.
            let es = filter
                .client_data
                .first()
                .map(|&v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(elem_size);
            if es == 0 {
                return Ok(data.to_vec());
            }
            unshuffle(data, es)
        }
        filter_id::FLETCHER32 => verify_fletcher32(data),
        filter_id::NBIT => crate::nbit::decode(data, &filter.client_data, expected_out_len),
        filter_id::SCALEOFFSET => {
            crate::scaleoffset::decode(data, &filter.client_data, expected_out_len)
        }
        filter_id::SZIP => {
            #[cfg(feature = "szip")]
            {
                crate::szip::decode(data, &filter.client_data, expected_out_len)
            }
            #[cfg(not(feature = "szip"))]
            {
                let _ = expected_out_len;
                Err(OxiH5Error::UnsupportedFilter(format!(
                    "szip filter (id {}) requires the `szip` Cargo feature",
                    filter.id
                )))
            }
        }
        other => Err(OxiH5Error::UnsupportedFilter(format!(
            "unknown filter id {other}"
        ))),
    }
}

/// Shuffle bytes: the HDF5 shuffle filter's **forward** transform.
///
/// The exact inverse of [`unshuffle`].  It groups the *i*-th byte of every
/// element together, which clusters the high-order bytes — often equal across
/// neighbouring samples — so a following compressor sees longer runs:
/// ```text
/// original: [elem[0] bytes, elem[1] bytes, ...]
/// shuffled: [byte[0] of every elem, then byte[1] of every elem, ...]
/// ```
///
/// This is the transform a writer applies before DEFLATE to reproduce
/// `shuffle=True, compression='gzip'`; the pair is encoded as two filter
/// descriptions (shuffle then deflate) in the pipeline message.
///
/// `elem_size` is the element width in bytes. Bytes after the last whole element
/// stay at the end, as in libhdf5.
///
/// # Errors
/// Returns [`OxiH5Error::Format`] if `elem_size` is 0.
pub fn shuffle(data: &[u8], elem_size: usize) -> Result<Vec<u8>, OxiH5Error> {
    if elem_size == 0 {
        return Err(OxiH5Error::Format(
            "shuffle: element size must be > 0".into(),
        ));
    }
    let n_elems = data.len() / elem_size;
    // Bytes after the last whole element, which occur when another filter comes
    // first, stay where they are.
    let mut out = data.to_vec();
    for byte_pos in 0..elem_size {
        for elem_idx in 0..n_elems {
            out[byte_pos * n_elems + elem_idx] = data[elem_idx * elem_size + byte_pos];
        }
    }
    Ok(out)
}

/// Un-shuffle bytes: reverses the HDF5 shuffle filter.
///
/// The shuffle filter reorders bytes so that the i-th byte of each element
/// are grouped together, improving compression ratios.
///
/// Given `n_elems` elements of `elem_size` bytes, the shuffled layout groups
/// all byte-positions together:
/// ```text
/// shuffled: [byte[0] of elem[0], byte[0] of elem[1], ..., byte[1] of elem[0], ...]
/// original: [elem[0] bytes, elem[1] bytes, ...]
/// ```
///
/// `elem_size`: number of bytes per element (must be > 0). Bytes after the last
/// whole element stay at the end.
pub fn unshuffle(data: &[u8], elem_size: usize) -> Result<Vec<u8>, OxiH5Error> {
    if elem_size == 0 {
        return Err(OxiH5Error::Format(
            "shuffle: element size must be > 0".into(),
        ));
    }
    let n_elems = data.len() / elem_size;
    // Bytes after the last whole element, which occur when another filter comes
    // first, stay where they are.
    let mut out = data.to_vec();
    for byte_pos in 0..elem_size {
        for elem_idx in 0..n_elems {
            out[elem_idx * elem_size + byte_pos] = data[byte_pos * n_elems + elem_idx];
        }
    }
    Ok(out)
}

/// Append a Fletcher-32 checksum: the HDF5 fletcher32 filter's **forward**
/// transform.
///
/// Returns `data` followed by its 4-byte little-endian Fletcher-32 checksum,
/// exactly as libhdf5 stores a fletcher32-filtered chunk (`H5Zfletcher32.c`
/// appends the checksum with a little-endian `UINT32ENCODE`).  [`verify_fletcher32`]
/// is the inverse, and h5py verifies the checksum natively when it reads the
/// chunk, so a wrong checksum makes the reference reader error.
pub fn append_fletcher32(data: &[u8]) -> Vec<u8> {
    let checksum = fletcher32_compute(data);
    let mut out = Vec::with_capacity(data.len() + 4);
    out.extend_from_slice(data);
    out.extend_from_slice(&checksum.to_le_bytes());
    out
}

/// Verify and strip the Fletcher-32 checksum from chunk data.
///
/// The last 4 bytes of `data` are the stored checksum (little-endian).
/// Returns the data with those 4 bytes removed, or an error if the
/// checksum does not match.
pub fn verify_fletcher32(data: &[u8]) -> Result<Vec<u8>, OxiH5Error> {
    if data.len() < 4 {
        return Err(OxiH5Error::Corrupted(
            "fletcher32: data too short to contain checksum".into(),
        ));
    }
    let (payload, checksum_bytes) = data.split_at(data.len() - 4);
    let stored = u32::from_le_bytes([
        checksum_bytes[0],
        checksum_bytes[1],
        checksum_bytes[2],
        checksum_bytes[3],
    ]);
    let computed = fletcher32_compute(payload);
    if stored != computed {
        return Err(OxiH5Error::Corrupted(format!(
            "fletcher32 mismatch: stored={stored:#010x}, computed={computed:#010x}"
        )));
    }
    Ok(payload.to_vec())
}

/// Compute the Fletcher-32 checksum over `data`, byte-for-byte as libhdf5 does.
///
/// This reproduces `H5_checksum_fletcher32` (H5checksum.c) exactly, not the
/// textbook `mod 65535` form: each 16-bit word is read big-endian
/// (`(data[0] << 8) | data[1]`), the two accumulators are 32-bit and wrap like
/// C's `uint32_t`, and the reduction is the deferred-carry fold
/// `(x & 0xffff) + (x >> 16)` applied every 360 words (the largest block for
/// which `sum2` cannot overflow 32 bits) and once more at the end.  The two
/// forms agree on almost all inputs but differ where a partial sum lands on
/// exactly `0xffff`, so matching libhdf5's variant is what keeps an
/// oxih5-written fletcher32 chunk verifiable by h5py.
///
/// A trailing odd byte is the high half of a 16-bit word, the low half zero.
fn fletcher32_compute(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let mut words = data.len() / 2;
    let mut i = 0usize;
    while words > 0 {
        let mut block = words.min(360);
        words -= block;
        while block > 0 {
            let word = (u32::from(data[i]) << 8) | u32::from(data[i + 1]);
            sum1 = sum1.wrapping_add(word);
            i += 2;
            sum2 = sum2.wrapping_add(sum1);
            block -= 1;
        }
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    if data.len() % 2 == 1 {
        sum1 = sum1.wrapping_add(u32::from(data[i]) << 8);
        sum2 = sum2.wrapping_add(sum1);
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    // Second reduction step so both sums are back inside 16 bits.
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    (sum2 << 16) | sum1
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inflate_deflate_roundtrip() {
        // Compress with oxiarc-deflate's zlib encoder, then inflate via our
        // HDF5 deflate-filter wrapper.
        let original: Vec<u8> = (0u8..=255).cycle().take(1000).collect();
        let compressed = oxiarc_deflate::zlib_compress(&original, 6).expect("zlib compress");
        let result = inflate_deflate(&compressed).expect("inflate_deflate");
        assert_eq!(result, original);
    }

    #[test]
    fn test_deflate_compress_roundtrip() {
        // Compress with our HDF5 deflate-filter wrapper, then inflate it back
        // through the matching decode half: the two must be exact inverses at
        // every compression level oxiarc-deflate accepts.
        let original: Vec<u8> = (0u8..=255).cycle().take(1000).collect();
        for level in 0..=MAX_DEFLATE_LEVEL {
            let compressed = deflate_compress(&original, level).expect("deflate_compress");
            let result = inflate_deflate(&compressed).expect("inflate_deflate");
            assert_eq!(result, original, "roundtrip failed at level {level}");
        }
    }

    #[test]
    fn test_deflate_compress_invalid_level_errors() {
        // Levels above 9 are not a valid zlib compression level.
        assert!(matches!(
            deflate_compress(b"payload", MAX_DEFLATE_LEVEL + 1),
            Err(OxiH5Error::Format(_))
        ));
    }

    #[test]
    fn test_inflate_deflate_bad_data_errors() {
        // Not a valid zlib stream.
        assert!(inflate_deflate(&[0xFF, 0xFF, 0xFF, 0xFF]).is_err());
    }

    #[test]
    fn test_apply_pipeline_deflate_only() {
        let original = b"the quick brown fox jumps over the lazy dog".to_vec();
        let compressed = oxiarc_deflate::zlib_compress(&original, 6).expect("compress");
        let pipeline = FilterPipeline {
            filters: vec![FilterInfo {
                id: filter_id::DEFLATE,
                name: Some("deflate".into()),
                flags: 0,
                client_data: vec![6],
            }],
        };
        let out = apply_pipeline(&compressed, &pipeline, 0, 1).expect("apply");
        assert_eq!(out, original);
    }

    #[test]
    fn test_apply_pipeline_shuffle_then_deflate() {
        // Write order: shuffle (filter[0]) then deflate (filter[1]).
        // Read order must invert: inflate first, then unshuffle.
        let elem_size = 4usize;
        // 3 i32 elements: 1, 2, 3 (little-endian).
        let original = vec![
            1u8, 0, 0, 0, //
            2, 0, 0, 0, //
            3, 0, 0, 0,
        ];
        // Apply shuffle, then compress the shuffled bytes.
        let shuffled = shuffle(&original, elem_size).expect("shuffle");
        let compressed = oxiarc_deflate::zlib_compress(&shuffled, 6).expect("compress");

        let pipeline = FilterPipeline {
            filters: vec![
                FilterInfo {
                    id: filter_id::SHUFFLE,
                    name: Some("shuffle".into()),
                    flags: 0,
                    client_data: vec![elem_size as u32],
                },
                FilterInfo {
                    id: filter_id::DEFLATE,
                    name: Some("deflate".into()),
                    flags: 0,
                    client_data: vec![6],
                },
            ],
        };
        let out = apply_pipeline(&compressed, &pipeline, 0, elem_size).expect("apply");
        assert_eq!(out, original);
    }

    #[test]
    fn test_apply_pipeline_filter_mask_skips() {
        // A pipeline with a single deflate filter, but the per-chunk mask
        // disables it (bit 0 set) → data passes through unchanged.
        let raw = b"uncompressed".to_vec();
        let pipeline = FilterPipeline {
            filters: vec![FilterInfo {
                id: filter_id::DEFLATE,
                name: None,
                flags: 0,
                client_data: vec![],
            }],
        };
        let out = apply_pipeline(&raw, &pipeline, 0b1, 1).expect("apply");
        assert_eq!(out, raw);
    }

    #[test]
    fn test_apply_pipeline_unknown_filter_errors() {
        let pipeline = FilterPipeline {
            filters: vec![FilterInfo {
                id: 999,
                name: Some("bogus".into()),
                flags: 0,
                client_data: vec![],
            }],
        };
        assert!(matches!(
            apply_pipeline(b"x", &pipeline, 0, 1),
            Err(OxiH5Error::UnsupportedFilter(_))
        ));
    }

    #[test]
    fn test_shuffle_is_the_inverse_of_unshuffle() {
        // Every element width a real dataset uses, over a chunk that is not a
        // whole multiple of the width in element *count* but is in bytes.
        for elem_size in [1usize, 2, 4, 8] {
            let data: Vec<u8> = (0..elem_size as u32 * 13)
                .map(|i| (i.wrapping_mul(37).wrapping_add(5) & 0xff) as u8)
                .collect();
            let shuffled = shuffle(&data, elem_size).expect("shuffle");
            let back = unshuffle(&shuffled, elem_size).expect("unshuffle");
            assert_eq!(
                back, data,
                "shuffle∘unshuffle must be identity (es={elem_size})"
            );
        }
    }

    #[test]
    fn test_shuffle_matches_hdf5_byte_layout() {
        // 3 four-byte elements 0x01020304, 0x05060708, 0x090a0b0c (big-endian
        // spelling), so byte position 0 groups {01,05,09}, position 1 {02,06,0a}…
        // This is the exact layout an h5py `shuffle=True` chunk stores.
        let data = vec![
            0x01u8, 0x02, 0x03, 0x04, //
            0x05, 0x06, 0x07, 0x08, //
            0x09, 0x0a, 0x0b, 0x0c,
        ];
        let expected = vec![
            0x01u8, 0x05, 0x09, // byte 0 of each element
            0x02, 0x06, 0x0a, // byte 1
            0x03, 0x07, 0x0b, // byte 2
            0x04, 0x08, 0x0c, // byte 3
        ];
        assert_eq!(shuffle(&data, 4).expect("shuffle"), expected);
    }

    #[test]
    fn test_shuffle_elem_size_1_is_identity() {
        let data = vec![9u8, 8, 7, 6, 5];
        assert_eq!(shuffle(&data, 1).expect("shuffle"), data);
    }

    #[test]
    fn test_shuffle_rejects_zero() {
        assert!(shuffle(&[1u8, 2, 3, 4], 0).is_err());
    }

    #[test]
    fn test_append_fletcher32_roundtrips_through_verify() {
        for len in [0usize, 1, 2, 3, 45, 148, 1000] {
            let payload: Vec<u8> = (0..len as u32)
                .map(|i| (i.wrapping_mul(131).wrapping_add(7) & 0xff) as u8)
                .collect();
            let with_checksum = append_fletcher32(&payload);
            assert_eq!(with_checksum.len(), payload.len() + 4);
            assert_eq!(
                verify_fletcher32(&with_checksum).expect("verify"),
                payload,
                "append then verify must recover the payload (len={len})"
            );
        }
    }

    #[test]
    fn test_fletcher32_matches_libhdf5_known_answers() {
        // Both vectors were checksummed by libhdf5 2.0.0 (h5py 3.16, fletcher32
        // filter) and the stored little-endian trailer read straight out of the
        // file — so these pin oxih5's checksum to the reference implementation,
        // odd-byte path included.
        let even: Vec<u8> = (0..37u32)
            .flat_map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes())
            .collect();
        assert_eq!(even.len(), 148);
        assert_eq!(fletcher32_compute(&even), 0xe017_de32);

        let odd: Vec<u8> = (0..45u32)
            .map(|i| (i.wrapping_mul(131).wrapping_add(7) & 0xff) as u8)
            .collect();
        assert_eq!(odd.len(), 45);
        assert_eq!(fletcher32_compute(&odd), 0xba61_9e4c);
    }

    #[test]
    fn test_unshuffle_roundtrip() {
        // 2 elements of 4 bytes each: [01 02 03 04] [05 06 07 08]
        // Shuffled layout groups all byte-0s, then byte-1s, etc.:
        //   [01 05 | 02 06 | 03 07 | 04 08]
        // Unshuffling should recover:
        //   [01 02 03 04 | 05 06 07 08]
        let shuffled = vec![0x01_u8, 0x05, 0x02, 0x06, 0x03, 0x07, 0x04, 0x08];
        let original = vec![0x01_u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let result = unshuffle(&shuffled, 4).expect("unshuffle failed");
        assert_eq!(result, original);
    }

    #[test]
    fn test_unshuffle_elem_size_1_is_identity() {
        let data = vec![1u8, 2, 3, 4, 5];
        let result = unshuffle(&data, 1).expect("unshuffle failed");
        assert_eq!(result, data);
    }

    #[test]
    fn test_unshuffle_zero_elem_size_errors() {
        let data = vec![1u8, 2, 3, 4];
        assert!(unshuffle(&data, 0).is_err());
    }

    #[test]
    fn test_shuffle_leaves_bytes_after_the_last_element() {
        let shuffled = shuffle(&[1u8, 2, 3, 4, 5], 2).expect("shuffle");
        assert_eq!(shuffled, [1, 3, 2, 4, 5]);
        assert_eq!(unshuffle(&shuffled, 2).expect("unshuffle"), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_fletcher32_valid() {
        let payload = b"abcdefgh";
        let checksum = fletcher32_compute(payload);
        let mut with_checksum = payload.to_vec();
        with_checksum.extend_from_slice(&checksum.to_le_bytes());
        let result = verify_fletcher32(&with_checksum).expect("verify failed");
        assert_eq!(result, payload);
    }

    #[test]
    fn test_fletcher32_corrupted() {
        let payload = b"hello world";
        let mut with_bad = payload.to_vec();
        with_bad.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        assert!(verify_fletcher32(&with_bad).is_err());
    }

    #[test]
    fn test_fletcher32_too_short() {
        assert!(verify_fletcher32(&[0u8; 3]).is_err());
    }

    #[test]
    fn test_unshuffle_2d_elements() {
        // 3 elements of 2 bytes each: [AA BB] [CC DD] [EE FF]
        // Shuffled: [AA CC EE | BB DD FF]
        let shuffled = vec![0xAA_u8, 0xCC, 0xEE, 0xBB, 0xDD, 0xFF];
        let expected = vec![0xAA_u8, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        let result = unshuffle(&shuffled, 2).expect("unshuffle failed");
        assert_eq!(result, expected);
    }

    // -----------------------------------------------------------------------
    // nbit helper tests
    // -----------------------------------------------------------------------

    // -----------------------------------------------------------------------
    // scaleoffset helper tests
    // -----------------------------------------------------------------------

    /// A filter gets what those before it made, which can be more than a chunk.
    #[test]
    fn filters_after_one_that_adds_bytes_are_undone_with_a_limit() {
        let data: Vec<u8> = (0..32u32).flat_map(|i| (i * 77).to_le_bytes()).collect();
        // With its checksum a chunk of 32 numbers has the size of 33.
        let last = [
            (filter_id::NBIT, vec![8, 0, 33, 1, 4, 0, 32, 0]),
            (filter_id::SCALEOFFSET, vec![2, 0, 33, 0, 4, 0, 0, 0]),
            #[cfg(feature = "szip")]
            (filter_id::SZIP, vec![141, 8, 32, 32]),
        ];
        for (id, client_data) in last {
            let filter = |id, client_data| FilterInfo {
                id,
                name: None,
                flags: 0,
                client_data,
            };
            let pipeline = FilterPipeline {
                filters: vec![
                    filter(filter_id::FLETCHER32, vec![]),
                    filter(id, client_data),
                ],
            };
            let (stored, skipped) =
                crate::filter_encode::encode_chunk(&data, &pipeline).expect("encode");
            assert_eq!(skipped, 0, "filter {id}");
            let back = apply_pipeline_sized(&stored, &pipeline, 0, 4, Some(data.len()));
            assert_eq!(back.expect("decode"), data, "filter {id}");
            assert!(apply_pipeline_sized(&stored, &pipeline, 0, 4, Some(64)).is_err());
        }
    }

    /// What a damaged chunk lacks must not read as zeros.
    #[test]
    fn a_chunk_that_ends_early_is_an_error() {
        let filter = |id, client_data| FilterPipeline {
            filters: vec![FilterInfo {
                id,
                name: None,
                flags: 0,
                client_data,
            }],
        };
        // All bits of four integers of four bytes, with the header.
        let mut scaled = vec![0; 21 + 16];
        (scaled[0], scaled[4]) = (32, 8);
        let scale = filter(filter_id::SCALEOFFSET, vec![2, 0, 4, 0, 4, 0, 0, 0]);
        let whole = apply_pipeline_sized(&scaled, &scale, 0, 4, Some(16));
        assert_eq!(whole.expect("whole").len(), 16);
        assert!(apply_pipeline_sized(&scaled[..33], &scale, 0, 4, Some(16)).is_err());
        let sum = filter(filter_id::FLETCHER32, vec![]);
        let short = append_fletcher32(&[7; 12]);
        assert!(apply_pipeline_sized(&short, &sum, 0, 4, Some(16)).is_err());
        assert!(apply_pipeline_sized(&short, &sum, 0, 4, Some(12)).is_ok());
    }
}
