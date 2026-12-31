//! The szip filter (id 4): lossless Rice coding of the differences between
//! neighbouring samples, as standardised in CCSDS 121.0-B.
//!
//! A chunk is the length of its data (4 bytes) and the coded samples. Numbers
//! of 32 and 64 bits are coded byte by byte: first the first byte of every
//! number, then the second. Each scanline is extended to whole blocks.
//!
//! `oxiarc-szip` decodes. Its encoder stores all samples uncoded, so the coder
//! is here, choosing the same options as libaec, the library that libhdf5 uses.

use crate::bitstream::{BitReader, BitWriter};
use oxih5_core::OxiH5Error;
use std::borrow::Cow;

/// Options in the filter's first parameter.
const OPTION_K13: u32 = 1;
const OPTION_EC: u32 = 4;
const OPTION_LSB: u32 = 8;
const OPTION_MSB: u32 = 16;
const OPTION_NN: u32 = 32;
const OPTION_RAW: u32 = 128;

const MAX_PIXELS_PER_BLOCK: u32 = 32;
const MAX_BLOCKS_PER_SCANLINE: usize = 128;
const MAX_PIXELS_PER_SCANLINE: usize = 4096;
/// Most blocks from one verbatim sample to the next, as in libaec.
const MAX_INTERVAL: usize = 4096;
/// A run of empty blocks ends at multiples of this many blocks.
const SEGMENT: usize = 64;

fn bad(what: impl std::fmt::Display) -> OxiH5Error {
    OxiH5Error::Format(format!("szip: {what}"))
}

/// The datatype properties that the filter depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pixel {
    /// Bytes of an element.
    pub size: usize,
    /// Whether the most significant byte comes first.
    pub big_endian: bool,
    /// Bits in use.
    pub precision: usize,
    /// Position of the lowest bit in use.
    pub offset: usize,
}

/// The filter's parameters for chunks of shape `chunk`, as `H5Pset_szip` and
/// libhdf5's datatype-dependent step derive them.
///
/// `nearest_neighbour` selects coding of differences (NN) over coding of the
/// values themselves (EC).
///
/// # Errors
///
/// [`OxiH5Error::Format`] when `pixels_per_block` is not an even number up to
/// 32, when a chunk has fewer elements than a block, or when elements have
/// not 1, 2, 4 or 8 bytes.
pub fn client_data(
    nearest_neighbour: bool,
    pixels_per_block: u32,
    pixel: Pixel,
    chunk: &[usize],
) -> Result<Vec<u32>, OxiH5Error> {
    if pixels_per_block == 0 || pixels_per_block % 2 != 0 || pixels_per_block > MAX_PIXELS_PER_BLOCK
    {
        return Err(bad(format!(
            "{pixels_per_block} pixels per block, not an even number from 2 to 32"
        )));
    }
    if !matches!(pixel.size, 1 | 2 | 4 | 8) {
        return Err(bad(format!("elements of {} bytes", pixel.size)));
    }
    let bits = match pixel.precision {
        _ if pixel.offset != 0 => pixel.size * 8,
        p => p,
    };
    let bits = match bits {
        0..=24 => bits,
        25..=32 => 32,
        _ => 64,
    };
    let block = pixels_per_block as usize;
    let elements = chunk
        .iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))
        .ok_or_else(|| bad("chunk is too large"))?;
    let line = chunk.last().copied().unwrap_or(0);
    let scanline = if line < block {
        if elements < block {
            return Err(bad(format!(
                "a chunk of {elements} elements is smaller than a block of {block}"
            )));
        }
        elements.min(block * MAX_BLOCKS_PER_SCANLINE)
    } else if line <= MAX_PIXELS_PER_SCANLINE {
        line.min(block * MAX_BLOCKS_PER_SCANLINE)
    } else {
        block * MAX_BLOCKS_PER_SCANLINE
    };
    let options = OPTION_K13
        | OPTION_RAW
        | if nearest_neighbour {
            OPTION_NN
        } else {
            OPTION_EC
        }
        | if pixel.big_endian {
            OPTION_MSB
        } else {
            OPTION_LSB
        };
    Ok(vec![
        options,
        pixels_per_block,
        bits as u32,
        scanline as u32,
    ])
}

/// How a chunk is cut into samples, blocks and scanlines.
#[derive(Debug, Clone, Copy)]
struct Layout {
    differences: bool,
    msb: bool,
    /// Samples in a block.
    block: usize,
    /// Bits of a sample.
    bits: usize,
    /// Bytes of a sample.
    bytes: usize,
    /// Bytes of a number whose bytes are samples of their own, otherwise 1.
    interleaved: usize,
    /// Samples in a scanline.
    line: usize,
}

impl Layout {
    fn parse(params: &[u32]) -> Result<Self, OxiH5Error> {
        let &[options, block, bits, line, ..] = params else {
            return Err(OxiH5Error::Corrupted(format!(
                "szip: {} parameters, need 4",
                params.len()
            )));
        };
        if block == 0 || block % 2 != 0 || block > 64 || line == 0 {
            return Err(bad(format!(
                "{block} pixels per block, {line} per scanline"
            )));
        }
        let (bits, bytes, interleaved) = match bits {
            1..=8 => (bits as usize, 1, 1),
            9..=16 => (bits as usize, 2, 1),
            17..=24 => (bits as usize, 4, 1),
            32 | 64 => (8, 1, bits as usize / 8),
            _ => return Err(bad(format!("{bits} bits per pixel"))),
        };
        Ok(Self {
            differences: options & OPTION_NN != 0,
            msb: options & OPTION_MSB != 0,
            block: block as usize,
            bits,
            bytes,
            interleaved,
            line: line as usize,
        })
    }

    /// Blocks from one verbatim sample to the next.
    fn interval(&self) -> usize {
        self.line.div_ceil(self.block)
    }

    /// Bits of the number that names a block's coding.
    fn id_bits(&self) -> usize {
        match self.bits {
            0..=8 => 3,
            9..=16 => 4,
            _ => 5,
        }
    }

    fn max(&self) -> u32 {
        (1 << self.bits) - 1
    }

    fn samples(&self, data: &[u8]) -> Vec<u32> {
        if self.interleaved > 1 {
            return (0..self.interleaved)
                .flat_map(|at| data.iter().skip(at).step_by(self.interleaved))
                .map(|&b| b.into())
                .collect();
        }
        let fold = |acc: u32, &b: &u8| (acc << 8) | u32::from(b);
        data.chunks_exact(self.bytes)
            .map(|s| {
                if self.msb {
                    s.iter().fold(0, fold)
                } else {
                    s.iter().rev().fold(0, fold)
                }
            })
            .collect()
    }

    /// The inverse of [`Self::samples`].
    fn store(&self, samples: &[u32], out: &mut [u8]) {
        if self.interleaved > 1 {
            let count = out.len() / self.interleaved;
            for (at, &s) in samples.iter().enumerate() {
                if let Some(byte) = out.get_mut(at % count * self.interleaved + at / count) {
                    *byte = s as u8;
                }
            }
            return;
        }
        for (element, s) in out.chunks_exact_mut(self.bytes).zip(samples) {
            if self.msb {
                element.copy_from_slice(&s.to_be_bytes()[4 - self.bytes..]);
            } else {
                element.copy_from_slice(&s.to_le_bytes()[..self.bytes]);
            }
        }
    }
}

/// Apply the filter to a whole chunk.
///
/// `None` when the coded samples would take more bytes than `data`; libhdf5
/// skips the filter for such a chunk.
///
/// # Errors
///
/// [`OxiH5Error::Format`] when `params` are not usable or `data` is not a whole
/// number of elements.
pub fn encode(data: &[u8], params: &[u32]) -> Result<Option<Vec<u8>>, OxiH5Error> {
    let layout = Layout::parse(params)?;
    if data.len() % (layout.bytes * layout.interleaved) != 0 {
        return Err(bad(format!("{} bytes are no whole elements", data.len())));
    }
    if layout.interval() > MAX_INTERVAL {
        return Err(bad(format!("{} pixels per scanline", layout.line)));
    }
    let length = u32::try_from(data.len()).map_err(|_| bad("chunk is too large"))?;
    let samples = layout.samples(data);
    let mut coder = Coder {
        layout,
        out: BitWriter::default(),
        split: 0,
    };
    for line in samples.chunks(layout.line) {
        let mut padded = line.to_vec();
        let fill = match line.last() {
            Some(&last) if layout.differences => last,
            _ => 0,
        };
        padded.resize(layout.interval() * layout.block, fill);
        coder.interval(&padded);
    }
    let coded = coder.out.finish();
    if coded.len() > data.len() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(4 + coded.len());
    out.extend_from_slice(&length.to_le_bytes());
    out.extend(coded);
    Ok(Some(out))
}

struct Coder {
    layout: Layout,
    out: BitWriter,
    /// Low bits stored as they are in the last block, where the search for the
    /// best number starts for the next one.
    split: usize,
}

impl Coder {
    /// `count` zeros and a one.
    fn unary(&mut self, count: u64) {
        let mut left = count;
        while left > 0 {
            let some = left.min(64);
            self.out.write(0, some as usize);
            left -= some;
        }
        self.out.write(1, 1);
    }

    /// Code whole blocks, from one verbatim sample to before the next.
    fn interval(&mut self, samples: &[u32]) {
        let Layout {
            block, differences, ..
        } = self.layout;
        let first = samples.first().copied().filter(|_| differences);
        let values = if differences {
            Cow::Owned(map_differences(samples, self.layout.max()))
        } else {
            Cow::Borrowed(samples)
        };
        let count = values.len() / block;
        let mut empty = 0;
        let mut empty_first = None;
        for (at, values) in values.chunks_exact(block).enumerate() {
            let first = first.filter(|_| at == 0);
            if values.iter().any(|&v| v != 0) {
                self.empty_blocks(empty, false, empty_first);
                empty = 0;
                self.block(values, first);
                continue;
            }
            if empty == 0 {
                empty_first = first;
            }
            empty += 1;
            if at + 1 == count || (at + 1) % SEGMENT == 0 {
                self.empty_blocks(empty, true, empty_first);
                empty = 0;
            }
        }
    }

    /// A run of blocks whose values are all zero; `to_end` when it reaches the
    /// end of the interval or segment.
    fn empty_blocks(&mut self, count: u64, to_end: bool, first: Option<u32>) {
        if count == 0 {
            return;
        }
        self.out.write(0, self.layout.id_bits() + 1);
        self.verbatim(first);
        self.unary(match count {
            1..=4 => count - 1,
            _ if to_end => 4,
            _ => count,
        });
    }

    fn verbatim(&mut self, first: Option<u32>) {
        if let Some(first) = first {
            self.out.write(first.into(), self.layout.bits);
        }
    }

    fn block(&mut self, values: &[u32], first: Option<u32>) {
        let Layout { bits, block, .. } = self.layout;
        let id_bits = self.layout.id_bits();
        let coded = &values[usize::from(first.is_some())..];
        let plain = (coded.len() * bits) as u64;
        let (split, split_length) = self.best_split(coded);
        self.split = split;
        let pair = |p: &[u32]| {
            let sum = u64::from(p[0]) + u64::from(p[1]);
            sum * (sum + 1) / 2 + u64::from(p[1])
        };
        // The one that ends each pair, and the bit that tells this coding from
        // a run of empty blocks.
        let pairs_length = values
            .chunks_exact(2)
            .fold(1 + block as u64 / 2, |acc, p| acc.saturating_add(pair(p)));

        if pairs_length <= split_length.min(plain.saturating_sub(1)) {
            self.out.write(1, id_bits + 1);
            self.verbatim(first);
            for p in values.chunks_exact(2) {
                self.unary(pair(p));
            }
        } else if split_length < plain {
            self.out.write(split as u128 + 1, id_bits);
            self.verbatim(first);
            for &v in coded {
                self.unary((v >> split).into());
            }
            for &v in coded {
                self.out.write(v.into(), split);
            }
        } else {
            self.out.write((1 << id_bits) - 1, id_bits);
            self.verbatim(first);
            for &v in coded {
                self.out.write(v.into(), bits);
            }
        }
    }

    /// The number of low bits to store as they are, and the length that gives.
    ///
    /// The length has one minimum. The search goes up from the last block's
    /// number, or down if that does not help; among equal lengths, the result
    /// depends on this order.
    fn best_split(&self, values: &[u32]) -> (usize, u64) {
        let most = (1 << self.layout.id_bits()) - 3;
        let count = values.len() as u64;
        let high = |split: usize| values.iter().map(|&v| u64::from(v >> split)).sum::<u64>();
        let mut best = (self.split, u64::MAX);
        let mut split = self.split;
        let mut improved = false;
        loop {
            let ones = high(split);
            let length = ones + count * (split as u64 + 1);
            if length >= best.1 {
                break;
            }
            improved = best.1 < u64::MAX;
            best = (split, length);
            if ones < count || split >= most {
                break;
            }
            split += 1;
        }
        if improved {
            return best;
        }
        for split in (0..self.split).rev() {
            let ones = high(split);
            let length = ones + count * (split as u64 + 1);
            if length >= best.1 {
                break;
            }
            best = (split, length);
            if ones >= count {
                break;
            }
        }
        best
    }
}

/// Each sample as its difference from the one before, mapped to a number that
/// is small when the difference is; the first becomes zero. Samples over `max`
/// wrap around, as they do in libaec.
fn map_differences(samples: &[u32], max: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(samples.len());
    let mut before = samples.first().copied().unwrap_or(0);
    for &sample in samples {
        let room = before.min(max.wrapping_sub(before));
        let distance = sample.abs_diff(before);
        out.push(if distance > room {
            room.wrapping_add(distance)
        } else if sample >= before {
            distance.wrapping_mul(2)
        } else {
            distance.wrapping_mul(2).wrapping_sub(1)
        });
        before = sample;
    }
    out
}

/// Undo [`map_differences`], given the first sample in the first place.
fn unmap_differences(values: &mut [u32], max: u32) {
    let mut before = values.first().copied().unwrap_or(0).min(max);
    for value in values.iter_mut().skip(1) {
        let mapped = (*value).min(max);
        let room = before.min(max - before);
        *value = if mapped > 2 * room {
            // Only one direction has values this far away.
            if before > max - before {
                max - mapped
            } else {
                mapped
            }
        } else if mapped % 2 == 0 {
            before + mapped / 2
        } else {
            before - mapped.div_ceil(2)
        };
        before = *value;
    }
}

/// Undo the filter. `limit` is the size the result cannot exceed.
pub(crate) fn decode(
    data: &[u8],
    params: &[u32],
    limit: Option<usize>,
) -> Result<Vec<u8>, OxiH5Error> {
    let layout = Layout::parse(params)?;
    let Some((length, coded)) = data.split_first_chunk::<4>() else {
        return Err(OxiH5Error::Corrupted(format!(
            "szip: chunk of {} bytes",
            data.len()
        )));
    };
    let length = u32::from_le_bytes(*length) as usize;
    if length % (layout.bytes * layout.interleaved) != 0 {
        return Err(bad(format!("{length} bytes are no whole elements")));
    }
    // A run of empty blocks takes a few bits and yields up to a segment, so
    // the coded data bounds the result.
    let most = coded
        .len()
        .saturating_mul(8 * SEGMENT * layout.block * layout.bytes);
    if length > most {
        return Err(OxiH5Error::Corrupted(format!(
            "szip: {length} bytes cannot come from {}",
            coded.len()
        )));
    }
    let mut out = crate::limits::alloc_filled(length, None, limit)?;
    let count = length / layout.bytes;
    let padded_line = layout.interval() * layout.block;
    // The end of the last scanline is only padding.
    let padded = (count / layout.line)
        .checked_mul(padded_line)
        .and_then(|n| n.checked_add(count % layout.line))
        .ok_or_else(|| bad("chunk is too large"))?;
    let mut samples = decode_samples(coded, &layout, padded)?;
    if padded_line != layout.line {
        let mut at = 0;
        samples.retain(|_| {
            at += 1;
            (at - 1) % padded_line < layout.line
        });
    }
    samples.truncate(count);
    layout.store(&samples, &mut out);
    Ok(out)
}

/// Decode `count` samples.
fn decode_samples(coded: &[u8], layout: &Layout, count: usize) -> Result<Vec<u32>, OxiH5Error> {
    use oxiarc_szip::SzipParams;

    if !matches!(layout.block, 8 | 16 | 32 | 64) {
        return decode_any_block(coded, layout, count)
            .ok_or_else(|| OxiH5Error::Corrupted("szip: damaged data".into()));
    }
    let params = SzipParams {
        bits_per_pixel: layout.bits as u8,
        pixels_per_block: layout.block as u32,
        samples: count,
        reference_sample_interval: (layout.interval() * layout.block) as u32,
        msb: true,
        nn_preprocess: layout.differences,
        rsi_byte_align: false,
    };
    let bytes = oxiarc_szip::decode(coded, &params)
        .map_err(|e| OxiH5Error::Corrupted(format!("szip: {e}")))?;
    // Its samples are big-endian.
    let layout = Layout {
        msb: true,
        interleaved: 1,
        ..*layout
    };
    Ok(layout.samples(&bytes))
}

/// Decode samples in blocks of a size that `oxiarc-szip` does not take. `None`
/// when the data is damaged.
fn decode_any_block(coded: &[u8], layout: &Layout, count: usize) -> Option<Vec<u32>> {
    let Layout { block, bits, .. } = *layout;
    let id_bits = layout.id_bits();
    let mut stream = BitReader::new(coded);
    let mut out: Vec<u32> = Vec::new();
    while out.len() < count {
        let start = out.len();
        let end = start + layout.interval() * block;
        while out.len() < end.min(count) {
            let at = (out.len() - start) / block;
            let after = out.len() + block;
            let first = layout.differences && at == 0;
            let id = stream.read(id_bits)? as usize;
            let low = id == 0;
            let pairs = low && stream.read(1)? == 1;
            if first {
                out.push(stream.read(bits)? as u32);
            }
            if pairs {
                while out.len() < after {
                    let code = unary(&mut stream)?;
                    let mut sum = 0;
                    while (sum + 1) * (sum + 2) / 2 <= code {
                        sum += 1;
                    }
                    let second = code - sum * (sum + 1) / 2;
                    // The first sample of an interval has no value in its pair.
                    if (after - out.len()) % 2 == 0 {
                        out.push((sum - second) as u32);
                    }
                    out.push(second as u32);
                }
            } else if low {
                let run = match unary(&mut stream)? {
                    n @ 0..=3 => n as usize + 1,
                    4 => (layout.interval() - at).min(SEGMENT - at % SEGMENT),
                    n => usize::try_from(n).ok()?,
                };
                if run > layout.interval() - at {
                    return None;
                }
                out.resize(after + (run - 1) * block, 0);
            } else if id == (1 << id_bits) - 1 {
                while out.len() < after {
                    out.push(stream.read(bits)? as u32);
                }
            } else {
                let from = out.len();
                while out.len() < after {
                    out.push(u32::try_from(unary(&mut stream)?).ok()?);
                }
                for value in &mut out[from..] {
                    *value = value.wrapping_shl(id as u32 - 1) | stream.read(id - 1)? as u32;
                }
            }
        }
        if layout.differences {
            unmap_differences(&mut out[start..], layout.max());
        }
    }
    Some(out)
}

/// The number of zeros before the next one.
fn unary(stream: &mut BitReader<'_>) -> Option<u64> {
    let mut count = 0;
    while stream.read(1)? == 0 {
        count += 1;
    }
    Some(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
            .collect()
    }

    /// Chunks that HDF5 1.14 wrote through netCDF: `>u2` in lines of 10 with
    /// differences, `<i4` in blocks of 10, and `u1` with runs of empty blocks.
    #[test]
    fn chunks_have_the_bytes_of_libhdf5() {
        for (params, data, chunk) in [
            (
                [177, 8, 16, 10],
                "03e803e903ec03f103f803f003ea03f703f503f503f703ea03f003f803f103ec03e903\
                 e803e903ec03f103f803f003ea03f703f503f503f703ea03f003f803f103ec03e903e8\
                 03e903ec03f103f803f0",
                "50000000403e8d54565bb4103d00fdc52b9829a4481fd00fc551fbb4c43023fa000181\
                 fc0974aad4623fd80000",
            ),
            (
                [141, 10, 32, 24],
                "fcfffffffcfffffffcfffffffdfffffffdfffffffdfffffffefffffffefffffffeffff\
                 ffffffffffffffffffffffffff00000000000000000000000001000000010000000100\
                 0000020000000200000002000000030000000300000003000000",
                "60000000ff9f9f9fbfbfbfdfdfdff80407ffff000010844224447fffffffffffffffff\
                 fffff80407ffff00000000000fffffffffffffffffffffc0203ffff800000000007fff\
                 fffffffffffffffffe0101ffffc00000000002",
            ),
            (
                [141, 8, 8, 96],
                "0000000000000000000000000000000000000000000000000000000000000000000000\
                 0000000000000000000000000000000000000000000000000000000000000000000000\
                 0301000000000000000000000000000000000000000000000000",
                "600000000009fc5020",
            ),
        ] {
            let (data, chunk) = (hex(data), hex(chunk));
            let coded = encode(&data, &params).expect("encode");
            assert_eq!(coded.as_deref(), Some(&chunk[..]), "{params:?}");
            assert_eq!(decode(&chunk, &params, None).expect("decode"), data);
        }
    }

    #[test]
    fn every_block_size_and_type_round_trips() {
        let mut state = 1u32;
        let mut random = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            state >> 16
        };
        for size in [1usize, 2, 4, 8] {
            for big_endian in [false, true] {
                for (precision, offset) in [(size * 8, 0), (size * 5, 0), (size * 5, 2)] {
                    let pixel = Pixel {
                        size,
                        big_endian,
                        precision,
                        offset,
                    };
                    for block in (2..=32).step_by(2) {
                        for shape in [&[32usize][..], &[70], &[9, 33], &[3, 4, 5], &[2, 4100]] {
                            if shape[0] == 2 && block != 8 {
                                continue;
                            }
                            let count: usize = shape.iter().product();
                            let sparse = random() % 2 == 0;
                            let data: Vec<u8> = (0..count)
                                .flat_map(|_| {
                                    let v = match random() % 50 {
                                        0 => u64::from(random()) % 40,
                                        _ if sparse => 0,
                                        n => u64::from(n) % 7,
                                    };
                                    let v = (v & ((1 << (size * 5)) - 1)) << offset;
                                    let mut bytes = v.to_le_bytes()[..size].to_vec();
                                    if big_endian {
                                        bytes.reverse();
                                    }
                                    bytes
                                })
                                .collect();
                            let nn = random() % 2 == 0;
                            let what = format!("{pixel:?} {block} {shape:?} {nn}");
                            let params = client_data(nn, block, pixel, shape).expect("parameters");
                            if let Some(coded) = encode(&data, &params).expect(&what) {
                                let back = decode(&coded, &params, Some(data.len())).expect(&what);
                                assert!(back == data, "{what}");
                                assert!(decode(&coded, &params, Some(data.len() - 1)).is_err());
                                let _ = decode(&coded[..coded.len() / 2], &params, None);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parameters_that_are_not_possible_are_errors() {
        let pixel = Pixel {
            size: 4,
            big_endian: false,
            precision: 32,
            offset: 0,
        };
        for block in [0, 7, 34] {
            assert!(client_data(true, block, pixel, &[100]).is_err(), "{block}");
        }
        assert!(client_data(true, 32, pixel, &[5, 6]).is_err());
        assert!(client_data(true, 8, Pixel { size: 16, ..pixel }, &[100]).is_err());
        for params in [
            &[][..],
            &[0, 8, 8],
            &[0, 0, 8, 8],
            &[0, 8, 40, 8],
            &[0, 8, 8, 0],
        ] {
            assert!(decode(&[8, 0, 0, 0, 1, 2, 3], params, None).is_err());
        }
        let params = [169, 8, 8, 8];
        assert!(decode(&[1, 2], &params, None).is_err());
        assert!(decode(&[255, 255, 255, 255, 0], &params, None).is_err());
    }
}
