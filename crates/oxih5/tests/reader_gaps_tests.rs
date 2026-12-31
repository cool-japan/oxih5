//! What version 0.3.0 learned to read, on files that libhdf5 2.0.0 wrote.
//!
//! `gen_fixtures.py` makes the files and lists what is in them. The far larger
//! comparison in `h5py_matrix_tests.rs` needs h5py; this one always runs.

use oxih5::{File, FileWriter, StorageLayout};

const EARLIEST: &str = "reader_gaps_earliest.h5";
const V110: &str = "reader_gaps_v110.h5";

fn open(name: &str) -> File {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    oxih5::open(format!("{dir}{name}")).expect("open")
}

fn ints(f: &File, path: &str) -> Vec<i32> {
    f.dataset(path).expect(path).as_i32().expect(path)
}

#[test]
fn a_user_block_shifts_every_address() {
    for name in [EARLIEST, V110] {
        let f = open(name);
        let chunks = f.chunk_locations("paged").expect("chunks");
        assert_eq!(chunks.len(), 1100, "{name}");
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        let bytes = std::fs::read(format!("{dir}{name}")).expect("read");
        assert_eq!(f.info().expect("info").file_size, bytes.len() as u64);
        for chunk in chunks {
            let at = chunk.address as usize;
            let value = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            assert_eq!(u64::from(value), chunk.offset[0], "{name}");
        }
    }
}

#[test]
fn dense_attributes_and_links_come_in_the_order_of_creation() {
    for name in [EARLIEST, V110] {
        let f = open(name);
        let g = f.group("dense").expect("group");
        let attrs = g.attrs().expect("attrs");
        let got: Vec<(String, Option<i64>)> =
            attrs.iter().map(|a| (a.name.clone(), a.as_i64())).collect();
        let want: Vec<(String, Option<i64>)> = (0..40)
            .rev()
            .map(|i| (format!("a{i:02}"), Some(3 * i)))
            .collect();
        assert_eq!(got, want, "{name}");

        let want: Vec<String> = (0..60).rev().map(|i| format!("link{i:02}")).collect();
        assert_eq!(g.member_names().expect("links"), want, "{name}");
        assert_eq!(ints(&f, "dense/link37"), [6; 4], "{name}");
        assert!(f.dataset("dense/link60").is_err(), "{name}");
    }
}

#[test]
fn an_attribute_can_have_a_committed_datatype() {
    for name in [EARLIEST, V110] {
        let f = open(name);
        let attrs = f.group("typed").expect("group").attrs().expect("attrs");
        assert_eq!(attrs[0].data, 0x3E00u16.to_le_bytes(), "{name}");
        // The datatype itself is no dataset.
        let datasets = f.dataset_names().expect("names");
        assert!(!datasets.contains(&"half".to_string()), "{name}");
    }
}

#[test]
fn data_never_written_is_the_fill_value_and_external_data_is_found() {
    for name in [EARLIEST, V110] {
        let f = open(name);
        assert_eq!(ints(&f, "never"), [6; 4], "{name}");
        assert_eq!(ints(&f, "raw"), (0..20).collect::<Vec<_>>(), "{name}");
        let info = f.dataset_info("raw").expect("info");
        assert_eq!(info.layout(), StorageLayout::External, "{name}");
    }
}

#[test]
fn lossy_and_bit_packing_filters_decode() {
    for name in [EARLIEST, V110] {
        let f = open(name);
        let so_int = f.dataset("so_int").expect("so_int").as_i16().expect("i16");
        let want: Vec<i16> = (0..60).map(|i| 100 + i % 50).collect();
        assert_eq!(so_int, want, "{name}");

        let so_float = f.dataset("so_float").expect("so_float");
        for (i, got) in so_float.as_f64().expect("f64").into_iter().enumerate() {
            assert!((got - i as f64 / 4.0).abs() < 1e-9, "{name} {i}: {got}");
        }

        let nbit = f.dataset("nbit").expect("nbit");
        for (i, b) in nbit.data.chunks_exact(2).enumerate() {
            // The file has eleven bits from bit three on.
            let value = i16::from_be_bytes([b[0], b[1]]);
            assert_eq!(i32::from(value), i as i32 - 30, "{name} {i}");
        }
        assert_eq!(ints(&f, "edge"), (0..50).collect::<Vec<_>>(), "{name}");
    }
}

#[test]
fn a_header_tells_shape_and_storage() {
    let f = open(V110);
    let info = f.dataset_info("edge").expect("info");
    assert_eq!(info.shape(), [10, 5]);
    assert_eq!(info.layout(), StorageLayout::Chunked(vec![7, 3]));
    assert_eq!(info.filters().filters[0].id, 1);
    let unfiltered = f.chunk_locations("edge").expect("chunks");
    assert_eq!(unfiltered.iter().filter(|c| c.filter_mask != 0).count(), 3);
    assert_eq!(
        f.dataset_info("never").expect("info").fill_value(),
        Some(&[6, 0, 0, 0][..])
    );
}

#[test]
fn virtual_datasets_fill_their_gaps_and_grow_with_their_sources() {
    let f = open(V110);
    #[rustfmt::skip]
    let want = [
         0,  1,  2, -1, -1, -1,
         3,  4,  5, 10, 11, 12,
        -1, -1, -1, 13, 14, 15,
        -1, -1, -1, -1, -1, -1,
    ];
    assert_eq!(ints(&f, "virtual"), want);
    let numbered = f.dataset("numbered").expect("numbered");
    assert_eq!(numbered.shape, [4, 3]);
    let want = [0., 1., 2., 3., 4., 5., 10., 11., 12., 13., 14., 15.];
    assert_eq!(numbered.as_f32().expect("f32"), want);
}

#[test]
fn chunks_without_an_index_are_numbered_by_the_maximum_shape() {
    let f = open(V110);
    assert_eq!(ints(&f, "implicit"), (0..16).collect::<Vec<_>>());
    let slab = f.dataset_slice("implicit", &[2..3, 1..4]).expect("slice");
    assert_eq!(slab.as_i32().expect("i32"), [9, 10, 11]);
}

#[test]
fn layout_messages_from_before_1_6_3_are_read() {
    for name in ["layout_v1.h5", "layout_v2.h5"] {
        let f = open(name);
        assert_eq!(ints(&f, "contig"), (0..6).collect::<Vec<_>>(), "{name}");
        assert_eq!(ints(&f, "chunk"), (0..10).collect::<Vec<_>>(), "{name}");
        assert_eq!(ints(&f, "never"), [9; 3], "{name}");

        let copy = std::env::temp_dir().join(format!("oxih5_{}_{name}", std::process::id()));
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        std::fs::copy(format!("{dir}/{name}"), &copy).expect("copy");
        oxih5::write_dataset_in_place(&copy, "contig", &5i32.to_le_bytes().repeat(6))
            .expect("overwrite");
        let changed = oxih5::open(&copy).expect("open");
        assert_eq!(ints(&changed, "contig"), [5; 6], "{name}");
        std::fs::remove_file(&copy).expect("remove");
    }
}

#[test]
fn a_mapped_file_finds_its_neighbours_in_the_given_directory() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let on_disk = std::fs::File::open(format!("{dir}/{V110}")).expect("open");
    let f = File::map(&on_disk).expect("map").with_source_dir(dir);
    drop(on_disk);
    assert_eq!(ints(&f, "raw"), (0..20).collect::<Vec<_>>());
    let elsewhere = f.with_source_dir(std::env::temp_dir().join("oxih5_no_such_directory"));
    assert!(elsewhere.dataset("raw").is_err());
}

#[test]
fn a_group_that_contains_itself_is_walked_once() {
    let mut w = FileWriter::new();
    w.write_dataset_i32("a/b/x", &[1], &[1]).expect("x");
    w.create_hard_link("a/b/up", "a").expect("link");
    let f = File::open_from_bytes(&w.build_to_vec().expect("build")).expect("open");
    let mut seen = Vec::new();
    f.walk(&mut |path, _| seen.push(path.to_string()))
        .expect("walk");
    assert!(seen.iter().any(|p| p == "/a/b/x"), "{seen:?}");
    assert!(seen.len() < 8, "{seen:?}");
    assert_eq!(ints(&f, "a/b/up/b/up/b/x"), [1]);
}

#[test]
fn a_virtual_dataset_can_name_its_own_file_or_no_source() {
    let f = open("reader_gaps_latest.h5");
    assert_eq!(ints(&f, "same_file"), [0, 1, 2, 3, 4, 5]);
    assert_eq!(ints(&f, "no_parts"), [9; 4]);
    assert_eq!(f.dataset_info("no_parts").expect("info").shape(), [4]);
}

#[test]
fn scaleoffset_with_all_bits_stores_chunks_unchanged() {
    let f = open("reader_gaps_latest.h5");
    for (kind, size) in [("u1", 1), ("i2", 2), ("i4", 4), ("u8", 8)] {
        for order in ["lt", "gt"] {
            let path = format!("raw_{order}_{kind}");
            let data = f.dataset(&path).expect(&path).data;
            let want: Vec<u8> = (0u64..10)
                .flat_map(|n| {
                    let mut bytes = n.to_le_bytes()[..size].to_vec();
                    if order == "gt" {
                        bytes.reverse();
                    }
                    bytes
                })
                .collect();
            assert_eq!(data, want, "{path}");
        }
    }
}

#[test]
fn the_root_has_a_header_address_too() {
    let f = open("reader_gaps_latest.h5");
    let root = f.header_addr_of("/").expect("root");
    assert!(root > 0);
    assert!(f.attrs_of(root).expect("attributes").is_empty());
}

#[test]
fn nested_virtual_datasets_are_read_once_each() {
    let f = open("vds_nested.h5");
    assert_eq!(ints(&f, "x15"), [0, 1, 2, 3, 4, 5, 6, 7]);
}

/// The names of external data files come from the file that is read.
#[test]
fn external_data_stays_in_the_directory_of_the_file() {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/reader_gaps_v110.h5"
    ))
    .expect("read");
    let name = b"reader_gaps_raw.bin";
    // Each part of the dataset has its own copy of the name.
    let places: Vec<usize> = (0..bytes.len() - name.len())
        .filter(|&at| bytes[at..].starts_with(name))
        .collect();
    assert!(!places.is_empty());
    let root = std::env::temp_dir().join(format!("oxih5_external_{}", std::process::id()));
    let dir = root.join("inner");
    std::fs::create_dir_all(&dir).expect("directory");
    // The names have the same length as the original one.
    std::fs::write(root.join("secretsecret.bin"), [7; 100]).expect("write");
    let path = dir.join("main.h5");
    let with_name = |new: &str| {
        assert_eq!(new.len(), name.len());
        let mut bytes = bytes.clone();
        for &at in &places {
            bytes[at..at + name.len()].copy_from_slice(new.as_bytes());
        }
        std::fs::write(&path, bytes).expect("write");
        oxih5::open(&path).expect("open")
    };
    let refused = |f: &File| {
        let e = f.dataset("raw").err().expect("outside").to_string();
        assert!(e.contains("with_external_data_anywhere"), "{e}");
    };

    let f = with_name("../secretsecret.bin");
    refused(&f);
    let allowed = f.with_external_data_anywhere();
    assert_eq!(ints(&allowed, "raw"), [0x0707_0707; 20]);
    refused(&with_name("/etc/nothing-at-all"));

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("../secretsecret.bin", dir.join("harmless-linked.bin"))
            .expect("link");
        refused(&with_name("harmless-linked.bin"));
    }

    // In memory there is no directory that the names could be relative to.
    refused(&File::open_from_bytes(&bytes).expect("open"));
    std::fs::remove_dir_all(&root).expect("remove");
}
