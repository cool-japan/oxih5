//! Records as h5py / libhdf5 lays them out: padded, nested, and holding
//! variable-length strings, in every storage layout and in both the old and the
//! new encoding of the datatype message.
//!
//! The expected values are the ones `gen_fixtures.py` writes.

// A one-dimensional slice is one range, which this lint takes for a typo.
#![allow(clippy::single_range_in_vec_init)]

use oxih5::{DimSelection, File};
use oxih5_core::{Dataset, Dtype};
use oxih5_format::values::{decode_dataset_compound, decode_vlen_sequences, Value};

const FIXTURES: [&str; 2] = ["compound_padded_earliest.h5", "compound_padded_latest.h5"];

fn open(name: &str) -> (File, Vec<u8>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let bytes = std::fs::read(&path).expect("fixture");
    (File::open(&path).expect("open"), bytes)
}

fn record(fields: &[(&str, Value)]) -> Value {
    Value::Compound(
        fields
            .iter()
            .map(|(name, value)| (name.to_string(), value.clone()))
            .collect(),
    )
}

/// Row `i` of the padded record: a = i + 1, b = i + 17.
fn pad_row(i: i64) -> Value {
    record(&[("a", Value::Int(i + 1)), ("b", Value::Int(i + 17))])
}

fn vlen_rows() -> Vec<Value> {
    ["x", "yy", "zzz"]
        .iter()
        .zip(1..)
        .map(|(s, a)| record(&[("a", Value::Int(a)), ("s", Value::Str(s.to_string()))]))
        .collect()
}

/// Decode with the declared record size, and check that leaving the stride to
/// the decoder gives the same.
fn rows(ds: &Dataset, bytes: &[u8]) -> Vec<Value> {
    let Dtype::Compound { fields, size } = &ds.dtype else {
        panic!("expected a compound, got {:?}", ds.dtype);
    };
    let n: usize = ds.shape.iter().product();
    assert_eq!(ds.data.len(), n * size, "whole records");
    let rows = decode_dataset_compound(bytes, &ds.data, fields, n, *size).expect("decode");
    assert_eq!(
        decode_dataset_compound(bytes, &ds.data, fields, n, 0).expect("decode"),
        rows
    );
    rows
}

#[test]
fn padded_records_read_the_same_in_every_layout() {
    let want: Vec<Value> = (0..5).map(pad_row).collect();
    for fixture in FIXTURES {
        let (f, bytes) = open(fixture);
        for name in ["pad_contig", "pad_chunk", "pad_gzip"] {
            let ds = f.dataset(name).expect(name);
            assert_eq!(ds.dtype.size(), Some(8), "{fixture}/{name}");
            assert_eq!(rows(&ds, &bytes), want, "{fixture}/{name}");
        }
    }
}

#[test]
fn padded_records_can_be_sliced() {
    for fixture in FIXTURES {
        let (f, bytes) = open(fixture);
        for name in ["pad_contig", "pad_chunk", "pad_gzip"] {
            let slice = f.dataset_slice(name, &[1..4]).expect(name);
            assert_eq!(
                rows(&slice, &bytes),
                [pad_row(1), pad_row(2), pad_row(3)],
                "{fixture}/{name}"
            );
            let every_other = f
                .dataset_hyperslab(
                    name,
                    &[DimSelection {
                        start: 0,
                        stride: 2,
                        count: 3,
                        block: 1,
                    }],
                )
                .expect(name);
            assert_eq!(
                rows(&every_other, &bytes),
                [pad_row(0), pad_row(2), pad_row(4)],
                "{fixture}/{name}"
            );
        }
    }
}

#[test]
fn an_array_of_padded_records_inside_a_record() {
    let pair = |a: i64, b: i64| record(&[("a", Value::Int(a)), ("b", Value::Int(b))]);
    let want: Vec<Value> = (0..3)
        .map(|i| {
            record(&[
                ("id", Value::Int(7 + i)),
                (
                    "p",
                    Value::Sequence(vec![
                        pair(2 * i + 1, 2 * i + 11),
                        pair(2 * i + 2, 2 * i + 12),
                    ]),
                ),
                ("z", Value::Float(i as f64 + 0.5)),
            ])
        })
        .collect();
    for fixture in FIXTURES {
        let (f, bytes) = open(fixture);
        for name in ["nested_contig", "nested_chunk"] {
            let ds = f.dataset(name).expect(name);
            assert_eq!(rows(&ds, &bytes), want, "{fixture}/{name}");
        }
    }
}

/// The shape of the mandatory `Group_F` table of an S-100 product.
#[test]
fn records_holding_variable_length_strings() {
    for fixture in FIXTURES {
        let (f, bytes) = open(fixture);
        for name in ["vlen_contig", "vlen_chunk", "vlen_gzip"] {
            let ds = f.dataset(name).expect(name);
            assert!(ds.dtype.contains_vlen());
            assert_eq!(rows(&ds, &bytes), vlen_rows(), "{fixture}/{name}");
        }
    }
}

#[test]
fn variable_length_sequences_of_padded_records() {
    for fixture in FIXTURES {
        let (f, bytes) = open(fixture);
        let ds = f.dataset("vlen_of_pad").expect("vlen_of_pad");
        let Dtype::VarLen { base } = &ds.dtype else {
            panic!("expected a sequence, got {:?}", ds.dtype);
        };
        assert_eq!(
            decode_vlen_sequences(&bytes, &ds.data, 2, base).expect("decode"),
            [
                Value::Sequence((0..2).map(pad_row).collect()),
                Value::Sequence((2..5).map(pad_row).collect()),
            ],
            "{fixture}"
        );
    }
}

#[test]
fn record_attributes() {
    for fixture in FIXTURES {
        let (f, _) = open(fixture);
        let root = f.root().expect("root");
        for view in root.attr_views().expect("attributes") {
            let want = match view.name() {
                "pad" => (0..5).map(pad_row).collect(),
                "vlen" => vlen_rows(),
                other => panic!("unexpected attribute {other}"),
            };
            assert_eq!(view.as_compound().expect("records"), want, "{fixture}");
        }
    }
}

#[test]
fn a_read_limit_stops_a_read_before_it_allocates() {
    let (f, _) = open(FIXTURES[0]);
    // 5 records of 8 bytes, in chunks of 2.
    let f = f.with_max_read_bytes(Some(39));
    let err = f.dataset("pad_gzip").err().expect("40 bytes are needed");
    assert!(format!("{err}").contains("read limit of 39"), "{err}");
    let root = f.root().expect("root");
    assert!(
        root.dataset("pad_gzip").is_err(),
        "groups inherit the limit"
    );
    assert_eq!(
        f.dataset_slice("pad_gzip", &[0..4])
            .expect("32 bytes")
            .data
            .len(),
        32
    );
    let f = f.with_max_read_bytes(Some(40));
    assert_eq!(f.dataset("pad_gzip").expect("fits").data.len(), 40);
}
