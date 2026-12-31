//! Filter pipeline message (0x000B) encoding.
//!
//! The message names the filters a chunk passed through on its way to disk, in
//! the order they were applied; a reader inverts them in reverse.  This writer
//! composes a pipeline from independent entry points and lays the filters down
//! here in the order h5py writes them: **scale-offset (id 6) or n-bit (id 5),
//! then shuffle (id 2), then deflate (id 1) or szip (id 4), then fletcher32
//! (id 3)**.
//!
//! Scale-offset, n-bit and szip record the chunk's element count, the datatype
//! and the fill value in their client data.  So the message is derived from the
//! whole dataset each time ([`resolve`]), and follows a chunk shape or fill
//! value that is set after the filter.
//!
//! # Two versions, one switch
//!
//! Version 1 pads both the filter name and the client data out to 8-byte
//! boundaries; version 2 drops the padding and omits the name entirely for a
//! filter whose id is below 256 (all of ours are).  [`PIPELINE_VERSION`]
//! picks between them and **everything else follows from it** — the message's
//! size, its body, and the constant the round-trip test checks — so flipping it
//! is a one-line change rather than an edit in three places that can half-apply.
//!
//! Version 1 is what we emit.  The file already declares superblock v0, object
//! header v1, dataspace v1 and layout v3, which is the set libhdf5 produces for
//! `libver='earliest'`; a v1 pipeline is the member of that set, and therefore
//! the combination third-party readers have seen most of.  The v2 encoder
//! exists because the alternative to having it is discovering we need it and
//! writing it under pressure.
//!
//! # The trap this module's test exists for
//!
//! `oxih5_format::message::parse_filter_pipeline` returns an **empty pipeline
//! with `Ok`** for any version byte that is neither 1 nor 2 — no error, no
//! diagnostic.  A dataset whose pipeline said version 3 would therefore read
//! back as an uncompressed dataset, and its compressed bytes would be handed to
//! the caller as if they were elements.  Nothing downstream can catch that, so
//! the encoders are round-tripped through the real parser here.

use super::image::Buf;
use oxih5_core::OxiH5Error;
use oxih5_format::{filters, nbit, scaleoffset};

use super::api_filters::ScaleOffset;
use super::elem::{fill_value_bytes, write_datatype_body};
use super::format::{fill_zero, write_u16_le, write_u32_le};
use super::pad8;
use super::tree::DatasetDesc;

/// HDF5 registered filter ids.
const SHUFFLE_FILTER_ID: u16 = 2;
const DEFLATE_FILTER_ID: u16 = 1;
const FLETCHER32_FILTER_ID: u16 = 3;
#[cfg(feature = "szip")]
const SZIP_FILTER_ID: u16 = 4;
const NBIT_FILTER_ID: u16 = 5;
const SCALEOFFSET_FILTER_ID: u16 = 6;

/// Filter names as libhdf5 writes them, NUL-terminated.  Version 1 stores the
/// name padded up to a multiple of 8 bytes; the padded *length* is what the
/// message's name-length field records.
const SHUFFLE_NAME: &[u8] = b"shuffle\0";
const DEFLATE_NAME: &[u8] = b"deflate\0";
const FLETCHER32_NAME: &[u8] = b"fletcher32\0";
#[cfg(feature = "szip")]
const SZIP_NAME: &[u8] = b"szip\0";
const NBIT_NAME: &[u8] = b"nbit\0";
const SCALEOFFSET_NAME: &[u8] = b"scaleoffset\0";

/// h5py marks all filters as optional (`H5Z_FLAG_OPTIONAL`, bit 0)
/// in the pipeline message and only fletcher32 as mandatory (flags 0); h5py records
/// exactly this, so matching it keeps a written pipeline byte-identical.
const H5Z_FLAG_OPTIONAL: u16 = 0x0001;

/// Version of the filter pipeline message the writer emits.
///
/// See the module documentation; changing this changes the emitted bytes and
/// nothing else.
pub(super) const PIPELINE_VERSION: u8 = 1;

/// Version-1 message header: version(1) nfilters(1) reserved(6).
const V1_HEADER: usize = 8;

/// Version-2 message header: version(1) nfilters(1).
const V2_HEADER: usize = 2;

/// One filter with its parameters, as the message lists it.
pub(super) struct FilterDesc {
    /// Registered filter id.
    id: u16,
    /// Message flags: [`H5Z_FLAG_OPTIONAL`], or 0 for fletcher32.
    flags: u16,
    /// NUL-terminated name, unpadded; version 1 pads it on disk.
    name: &'static [u8],
    /// The filter's parameters; none for fletcher32.
    client_data: Vec<u32>,
}

impl FilterDesc {
    fn optional(id: u16, name: &'static [u8], client_data: Vec<u32>) -> Self {
        Self {
            id,
            flags: H5Z_FLAG_OPTIONAL,
            name,
            client_data,
        }
    }

    /// Run `data` through the filter; `None` when the chunk is to be stored
    /// without it.
    ///
    /// # Errors
    ///
    /// As the encoders in `oxih5_format`.
    pub(super) fn encode(&self, data: &[u8]) -> Result<Option<Vec<u8>>, OxiH5Error> {
        let first = self.client_data.first().copied().unwrap_or(0);
        Ok(Some(match self.id {
            SCALEOFFSET_FILTER_ID => scaleoffset::encode(data, &self.client_data)?,
            NBIT_FILTER_ID => nbit::encode(data, &self.client_data)?,
            SHUFFLE_FILTER_ID => filters::shuffle(data, first as usize)?,
            DEFLATE_FILTER_ID => filters::deflate_compress(data, first as u8)?,
            #[cfg(feature = "szip")]
            SZIP_FILTER_ID => return oxih5_format::szip::encode(data, &self.client_data),
            FLETCHER32_FILTER_ID => filters::append_fletcher32(data),
            other => {
                return Err(OxiH5Error::Format(format!(
                    "internal writer error: no encoder for filter {other}"
                )))
            }
        }))
    }
}

/// The filters of `ds` for chunks of `chunk_shape`, in the order they are
/// applied; empty without any.
///
/// # Errors
///
/// `OxiH5Error::Format` if two filters exclude each other, or if one cannot
/// work on the dataset's datatype or chunk shape.
pub(super) fn resolve(
    ds: &DatasetDesc,
    chunk_shape: &[usize],
) -> Result<Vec<FilterDesc>, OxiH5Error> {
    let Some(filter) = &ds.filter else {
        return Ok(Vec::new());
    };
    let refuse = |what: &str| Err(OxiH5Error::Format(format!("dataset '{}': {what}", ds.name)));
    let packed = filter.scaleoffset.is_some() || filter.nbit;
    if filter.scaleoffset.is_some() && filter.nbit {
        return refuse("scale-offset and n-bit both pack the elements; only one can be used");
    }
    if filter.szip.is_some() && filter.deflate.is_some() {
        return refuse("szip and deflate both compress the chunks; only one can be used");
    }
    if filter.szip.is_some() && packed {
        return refuse(
            "szip needs whole elements, which scale-offset and n-bit do not leave; \
             use deflate with them",
        );
    }

    let count = chunk_shape
        .iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))
        .ok_or_else(|| OxiH5Error::Format(format!("dataset '{}': chunk is too large", ds.name)))?;
    let mut descs = Vec::with_capacity(4);
    if let Some(mode) = filter.scaleoffset {
        let data = scaleoffset_client_data(ds, mode, count)?;
        descs.push(FilterDesc::optional(
            SCALEOFFSET_FILTER_ID,
            SCALEOFFSET_NAME,
            data,
        ));
    }
    if filter.nbit {
        let data = nbit::client_data(&datatype_message(ds)?, count)?;
        descs.push(FilterDesc::optional(NBIT_FILTER_ID, NBIT_NAME, data));
    }
    if filter.shuffle {
        let size = ds.elem_size() as u32;
        descs.push(FilterDesc::optional(
            SHUFFLE_FILTER_ID,
            SHUFFLE_NAME,
            vec![size],
        ));
    }
    if let Some(level) = filter.deflate {
        descs.push(FilterDesc::optional(
            DEFLATE_FILTER_ID,
            DEFLATE_NAME,
            vec![level.into()],
        ));
    }
    #[cfg(feature = "szip")]
    if let Some((coding, pixels_per_block)) = filter.szip {
        let nearest = coding == super::api_filters::SzipCoding::NearestNeighbor;
        let pixel = szip_pixel(ds)?;
        let data = oxih5_format::szip::client_data(nearest, pixels_per_block, pixel, chunk_shape)?;
        descs.push(FilterDesc::optional(SZIP_FILTER_ID, SZIP_NAME, data));
    }
    if filter.fletcher32 {
        descs.push(FilterDesc {
            id: FLETCHER32_FILTER_ID,
            flags: 0,
            name: FLETCHER32_NAME,
            client_data: Vec::new(),
        });
    }
    Ok(descs)
}

/// [`resolve`] from the layout message's chunk dimensions, which end with the
/// element size.
///
/// # Errors
///
/// As [`resolve`].
pub(super) fn resolve_dims(
    ds: &DatasetDesc,
    chunk_dims: &[u32],
) -> Result<Vec<FilterDesc>, OxiH5Error> {
    let real = chunk_dims.len().saturating_sub(1);
    let shape: Vec<usize> = chunk_dims[..real].iter().map(|&n| n as usize).collect();
    resolve(ds, &shape)
}

/// The dataset's datatype message.
fn datatype_message(ds: &DatasetDesc) -> Result<Vec<u8>, OxiH5Error> {
    if let Some(body) = ds.datatype_body() {
        return Ok(body.to_vec());
    }
    let mut body = vec![0; ds.elem_type.dt_body_size()];
    write_datatype_body(&mut body, 0, ds.elem_type)?;
    Ok(body)
}

/// Class and class bits of a datatype message, and its size.
fn datatype_head(message: &[u8]) -> Option<(u8, u8, usize)> {
    let head = message.get(..8)?;
    let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    Some((head[0] & 0x0F, head[1], size as usize))
}

/// Client data of scale-offset, which takes integers and floats only.
fn scaleoffset_client_data(
    ds: &DatasetDesc,
    mode: ScaleOffset,
    count: usize,
) -> Result<Vec<u32>, OxiH5Error> {
    let refuse = |what: String| Err(OxiH5Error::Format(format!("dataset '{}': {what}", ds.name)));
    let message = datatype_message(ds)?;
    let (element, factor) = match (datatype_head(&message), mode) {
        (Some((0, bits, size)), ScaleOffset::IntegerAuto | ScaleOffset::IntegerBits(_)) => {
            let factor = match mode {
                ScaleOffset::IntegerBits(0) => {
                    return refuse("scale-offset needs at least one bit per integer".to_string())
                }
                ScaleOffset::IntegerBits(n) => n,
                _ => 0,
            };
            let element = scaleoffset::Element::Integer {
                size,
                signed: bits & 8 != 0,
                big_endian: bits & 1 != 0,
            };
            (element, factor)
        }
        (Some((1, bits, size)), ScaleOffset::DecimalDigits(digits)) => {
            let big_endian = bits & 1 != 0;
            (scaleoffset::Element::Float { size, big_endian }, digits)
        }
        (Some((0, ..)), _) => {
            return refuse("integers take no decimal digits for scale-offset".to_string())
        }
        (Some((1, ..)), _) => {
            return refuse(
                "floats need the number of decimal digits to keep for scale-offset".to_string(),
            )
        }
        _ => {
            return refuse("scale-offset works on datasets of integers or floats only".to_string())
        }
    };
    scaleoffset::client_data(element, factor, count, fill_value_bytes(&ds.attrs))
}

/// What szip takes as one pixel: a number, also inside an enumeration (which a
/// boolean is) or an array.
#[cfg(feature = "szip")]
fn szip_pixel(ds: &DatasetDesc) -> Result<oxih5_format::szip::Pixel, OxiH5Error> {
    let refuse = || {
        OxiH5Error::Format(format!(
            "dataset '{}': szip works on numbers, and arrays of them, only",
            ds.name
        ))
    };
    let message = datatype_message(ds)?;
    let mut rest = message.as_slice();
    let mut whole_only = false;
    loop {
        let (class, bits, size) = datatype_head(rest).ok_or_else(refuse)?;
        match class {
            0 | 1 | 4 => {
                let field = |at: usize| -> Option<usize> {
                    Some(u16::from_le_bytes([*rest.get(at)?, *rest.get(at + 1)?]).into())
                };
                let offset = field(8).ok_or_else(refuse)?;
                let precision = field(10).ok_or_else(refuse)?;
                if whole_only && (offset != 0 || precision != size * 8) {
                    return Err(refuse());
                }
                return Ok(oxih5_format::szip::Pixel {
                    size,
                    big_endian: bits & 1 != 0,
                    precision,
                    offset,
                });
            }
            8 => rest = rest.get(8..).ok_or_else(refuse)?,
            10 => {
                whole_only = true;
                let rank = usize::from(*rest.get(8).ok_or_else(refuse)?);
                // Version 3 dropped three unused bytes and a permutation.
                let base = if rest[0] >> 4 >= 3 {
                    9 + 4 * rank
                } else {
                    12 + 8 * rank
                };
                rest = rest.get(base..).ok_or_else(refuse)?;
            }
            _ => return Err(refuse()),
        }
    }
}

/// Bytes one filter description occupies in a version-1 message: the fixed
/// 8-byte header, then the name padded to 8, then the client data padded to 8.
fn v1_desc_size(desc: &FilterDesc) -> usize {
    8 + pad8(desc.name.len()) + pad8(desc.client_data.len() * 4)
}

/// Bytes one filter description occupies in a version-2 message: id(2)
/// flags(2) ndata(2) and the unpadded client data — no name, for an id below
/// 256.
fn v2_desc_size(desc: &FilterDesc) -> usize {
    6 + desc.client_data.len() * 4
}

/// Body size of the pipeline message for `descs`.
pub(super) fn body_size(descs: &[FilterDesc]) -> usize {
    if PIPELINE_VERSION == 1 {
        V1_HEADER + descs.iter().map(v1_desc_size).sum::<usize>()
    } else {
        V2_HEADER + descs.iter().map(v2_desc_size).sum::<usize>()
    }
}

/// Write the pipeline body for `descs` at `start`; returns bytes written,
/// always [`body_size`].
pub(super) fn write_body(buf: &mut dyn Buf, start: usize, descs: &[FilterDesc]) -> usize {
    if PIPELINE_VERSION == 1 {
        write_v1(buf, start, descs)
    } else {
        write_v2(buf, start, descs)
    }
}

/// Version-1 encoder — each filter named, name-padded and client-data-padded.
fn write_v1(buf: &mut dyn Buf, start: usize, descs: &[FilterDesc]) -> usize {
    let total = V1_HEADER + descs.iter().map(v1_desc_size).sum::<usize>();
    fill_zero(buf, start, total);
    buf[start] = 1; // version
    buf[start + 1] = descs.len() as u8; // number of filters
                                        // bytes 2..8 reserved, left zero

    let mut pos = start + V1_HEADER;
    for desc in descs {
        let name_len = pad8(desc.name.len());
        let ndata = desc.client_data.len() as u16;
        write_u16_le(buf, pos, desc.id);
        write_u16_le(buf, pos + 2, name_len as u16);
        write_u16_le(buf, pos + 4, desc.flags);
        write_u16_le(buf, pos + 6, ndata);
        buf[pos + 8..pos + 8 + desc.name.len()].copy_from_slice(desc.name);
        // The name's padding bytes are already zero from `fill_zero`.
        pos += 8 + name_len;
        for (i, &value) in desc.client_data.iter().enumerate() {
            write_u32_le(buf, pos + i * 4, value);
        }
        pos += pad8(desc.client_data.len() * 4);
    }
    total
}

/// Version-2 encoder — no name, no padding, for filter ids below 256.
fn write_v2(buf: &mut dyn Buf, start: usize, descs: &[FilterDesc]) -> usize {
    let total = V2_HEADER + descs.iter().map(v2_desc_size).sum::<usize>();
    fill_zero(buf, start, total);
    buf[start] = 2; // version
    buf[start + 1] = descs.len() as u8; // number of filters

    let mut pos = start + V2_HEADER;
    for desc in descs {
        let ndata = desc.client_data.len() as u16;
        write_u16_le(buf, pos, desc.id);
        write_u16_le(buf, pos + 2, desc.flags);
        write_u16_le(buf, pos + 4, ndata);
        pos += 6;
        for &value in &desc.client_data {
            write_u32_le(buf, pos, value);
            pos += 4;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write::elem::ElemType;
    use crate::write::tree::{Filter, MaxShape, Storage};
    use oxih5_format::message::parse_filter_pipeline;

    /// The filters of a dataset of `count` numbers in one chunk.
    fn descriptors_of(elem_type: ElemType, filter: &Filter, count: usize) -> Vec<FilterDesc> {
        let ds = DatasetDesc {
            name: "ds".to_string(),
            raw: Vec::new(),
            shape: vec![count],
            elem_type,
            dtype: None,
            attrs: Vec::new(),
            storage: Storage::Chunked {
                chunk_shape: vec![count],
                max_shape: MaxShape::Fixed,
            },
            filter: Some(*filter),
            vlen_strings: None,
            vlen_seqs: None,
            creation_order: 0,
            refs: Default::default(),
        };
        resolve(&ds, &[count]).expect("filters")
    }

    fn descriptors(filter: &Filter, elem_size: usize) -> Vec<FilterDesc> {
        let elem_type = if elem_size == 8 {
            ElemType::F64
        } else {
            ElemType::I32
        };
        descriptors_of(elem_type, filter, 8)
    }

    /// A deflate-only pipeline at `level`.
    fn deflate(level: u8) -> Filter {
        Filter {
            deflate: Some(level),
            ..Filter::default()
        }
    }

    /// Every non-empty subset of the three filters, as `(shuffle, deflate,
    /// fletcher32)` tuples paired with the ids they must encode to, in order.
    fn cases() -> Vec<(Filter, Vec<u16>)> {
        vec![
            (
                Filter {
                    shuffle: true,
                    ..Filter::default()
                },
                vec![SHUFFLE_FILTER_ID],
            ),
            (deflate(6), vec![DEFLATE_FILTER_ID]),
            (
                Filter {
                    fletcher32: true,
                    ..Filter::default()
                },
                vec![FLETCHER32_FILTER_ID],
            ),
            (
                Filter {
                    shuffle: true,
                    deflate: Some(6),
                    ..Filter::default()
                },
                vec![SHUFFLE_FILTER_ID, DEFLATE_FILTER_ID],
            ),
            (
                Filter {
                    shuffle: true,
                    fletcher32: true,
                    ..Filter::default()
                },
                vec![SHUFFLE_FILTER_ID, FLETCHER32_FILTER_ID],
            ),
            (
                Filter {
                    deflate: Some(9),
                    fletcher32: true,
                    ..Filter::default()
                },
                vec![DEFLATE_FILTER_ID, FLETCHER32_FILTER_ID],
            ),
            (
                Filter {
                    shuffle: true,
                    deflate: Some(6),
                    fletcher32: true,
                    ..Filter::default()
                },
                vec![SHUFFLE_FILTER_ID, DEFLATE_FILTER_ID, FLETCHER32_FILTER_ID],
            ),
        ]
    }

    /// Every pipeline the writer can emit must survive the parser oxih5 reads
    /// files with, at both message versions, and read back the exact filters —
    /// in the exact order — that were asked for.
    ///
    /// The parser accepts an unknown version silently and reports *no filters*,
    /// so a mis-encoded version byte does not fail here by accident: the filter
    /// list assertions are what catch it.
    #[test]
    fn every_pipeline_parses_to_the_filters_it_encodes() {
        let elem_size = 4;
        for (filter, ids) in cases() {
            let descs = descriptors(&filter, elem_size);
            for (version, header, encode) in [
                (
                    1u8,
                    V1_HEADER,
                    write_v1 as fn(&mut dyn Buf, usize, &[FilterDesc]) -> usize,
                ),
                (2, V2_HEADER, write_v2),
            ] {
                let size = header
                    + descs
                        .iter()
                        .map(if version == 1 {
                            v1_desc_size
                        } else {
                            v2_desc_size
                        })
                        .sum::<usize>();
                let mut buf = vec![0xEEu8; size + 8];
                assert_eq!(encode(&mut buf, 0, &descs), size, "v{version} body size");
                assert_eq!(buf[0], version, "v{version} version byte");
                assert_eq!(buf[1] as usize, ids.len(), "v{version} filter count");
                assert!(
                    buf[size..].iter().all(|&b| b == 0xEE),
                    "v{version} wrote past its body"
                );

                let pipeline = parse_filter_pipeline(&buf[..size]).expect("parse");
                let got: Vec<u16> = pipeline.filters.iter().map(|f| f.id).collect();
                assert_eq!(got, ids, "v{version} filter ids and order");

                // Client data must be exactly what each filter carries.
                for f in &pipeline.filters {
                    match f.id {
                        SHUFFLE_FILTER_ID => assert_eq!(f.client_data, vec![4]),
                        DEFLATE_FILTER_ID => assert!(!f.client_data.is_empty()),
                        FLETCHER32_FILTER_ID => assert!(f.client_data.is_empty()),
                        other => panic!("unexpected filter id {other}"),
                    }
                }
            }
        }
    }

    /// `body_size` and the emitters must agree, at whichever version is live.
    #[test]
    fn body_size_matches_what_the_emitter_writes() {
        for (filter, _) in cases() {
            let descs = descriptors(&filter, 4);
            let size = body_size(&descs);
            let mut buf = vec![0u8; size];
            assert_eq!(write_body(&mut buf, 0, &descs), size);
        }
    }

    /// The exact bytes of the all-three pipeline, so a reshuffle of the encoder
    /// shows up here rather than in a file libhdf5 rejects.  This is the 80-byte
    /// body h5py (libver='earliest') writes for `shuffle=True,
    /// compression='gzip', compression_opts=6, fletcher32=True` over an int32
    /// dataset, read straight out of the file.
    #[test]
    fn v1_all_three_is_byte_exact_with_h5py() {
        let filter = Filter {
            shuffle: true,
            deflate: Some(6),
            fletcher32: true,
            ..Filter::default()
        };
        assert_eq!(PIPELINE_VERSION, 1, "this vector is the v1 encoding");
        let descs = descriptors(&filter, 4);
        let size = body_size(&descs);
        assert_eq!(size, 80);
        let mut buf = vec![0u8; size];
        assert_eq!(write_body(&mut buf, 0, &descs), size);

        #[rustfmt::skip]
        let want: Vec<u8> = vec![
            0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // version 1, 3 filters, reserved
            0x02, 0x00, 0x08, 0x00, 0x01, 0x00, 0x01, 0x00, // shuffle: id 2, name_len 8, flags 1, ndata 1
            b's', b'h', b'u', b'f', b'f', b'l', b'e', 0x00, // "shuffle\0"
            0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // client data = elem_size 4, padded
            0x01, 0x00, 0x08, 0x00, 0x01, 0x00, 0x01, 0x00, // deflate: id 1, name_len 8, flags 1, ndata 1
            b'd', b'e', b'f', b'l', b'a', b't', b'e', 0x00, // "deflate\0"
            0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // client data = level 6, padded
            0x03, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, // fletcher32: id 3, name_len 16, flags 0, ndata 0
            b'f', b'l', b'e', b't', b'c', b'h', b'e', b'r', //
            b'3', b'2', 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // "fletcher32\0" padded to 16
        ];
        assert_eq!(buf, want);
    }

    /// A one-filter deflate body is still exactly what libhdf5 writes for it,
    /// now with the optional flag h5py sets.
    #[test]
    fn v1_single_deflate_is_byte_exact() {
        let descs = descriptors(&deflate(6), 8);
        let mut buf = vec![0u8; body_size(&descs)];
        write_body(&mut buf, 0, &descs);
        #[rustfmt::skip]
        let want: Vec<u8> = vec![
            0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // version 1, 1 filter
            0x01, 0x00, 0x08, 0x00, 0x01, 0x00, 0x01, 0x00, // deflate: id 1, name_len 8, flags 1, ndata 1
            b'd', b'e', b'f', b'l', b'a', b't', b'e', 0x00, // "deflate\0"
            0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // level 6, padded
        ];
        assert_eq!(buf, want);
    }

    /// Version 1 names each filter; version 2 omits the name for ids below 256.
    #[test]
    fn only_version_1_carries_the_filter_names() {
        let descs = descriptors(&deflate(6), 4);
        let mut buf = vec![0u8; V1_HEADER + descs.iter().map(v1_desc_size).sum::<usize>()];
        write_v1(&mut buf, 0, &descs);
        assert_eq!(
            parse_filter_pipeline(&buf).expect("parse").filters[0]
                .name
                .as_deref(),
            Some("deflate"),
            "v1 stores the name"
        );

        let mut buf = vec![0u8; V2_HEADER + descs.iter().map(v2_desc_size).sum::<usize>()];
        write_v2(&mut buf, 0, &descs);
        assert_eq!(
            parse_filter_pipeline(&buf).expect("parse").filters[0].name,
            None,
            "v2 omits it"
        );
    }

    /// The pipeline message h5py writes for eight big-endian 16-bit integers
    /// with `scaleoffset=0, shuffle=True`: 20 parameters, then one, padded.
    #[test]
    fn scaleoffset_comes_first_with_twenty_parameters() {
        let filter = Filter {
            shuffle: true,
            scaleoffset: Some(ScaleOffset::IntegerAuto),
            ..Filter::default()
        };
        let elem_type = ElemType::BigEndian(crate::write::elem::NumType::I16);
        let descs = descriptors_of(elem_type, &filter, 8);
        let mut buf = vec![0u8; body_size(&descs)];
        write_body(&mut buf, 0, &descs);
        let mut want = vec![1, 2, 0, 0, 0, 0, 0, 0, 6, 0, 16, 0, 1, 0, 20, 0];
        want.extend(b"scaleoffset\0\0\0\0\0");
        for value in [2u32, 0, 8, 0, 2, 1, 1, 1].into_iter().chain([0; 12]) {
            want.extend(value.to_le_bytes());
        }
        want.extend([2, 0, 8, 0, 1, 0, 1, 0]);
        want.extend(b"shuffle\0");
        want.extend([2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(buf, want);
    }
}
