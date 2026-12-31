//! What `FileEditor` does without h5py, and what it refuses.

#![allow(clippy::single_range_in_vec_init)]

use std::path::PathBuf;

use oxih5::{ByteOrder, Dtype, FileEditor, FileWriter, NumericValues, OxiH5Error};

/// A copy of a fixture that disappears with the test.
struct Copy(PathBuf);

impl Copy {
    fn path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("oxih5_edit_{}_{name}", std::process::id()))
    }

    fn of(fixture: &str, test: &str) -> Self {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        let path = Self::path(&format!("{test}_{fixture}"));
        std::fs::copy(format!("{dir}{fixture}"), &path).expect("copy");
        Self(path)
    }

    fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.0).expect("read")
    }

    fn ints(&self, path: &str) -> Vec<i32> {
        let file = oxih5::open(&self.0).expect("open");
        file.dataset(path).expect(path).as_i32().expect(path)
    }
}

impl Drop for Copy {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn le(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_type() -> Dtype {
    Dtype::Int {
        size: 4,
        signed: true,
        order: ByteOrder::Little,
    }
}

#[test]
fn appending_to_a_file_of_our_own() {
    let file = Copy(Copy::path("own.h5"));
    let mut writer = FileWriter::new();
    writer
        .create_dataset_unlimited(
            "g/log",
            &[3, 2],
            &[2, 2],
            &i32_type(),
            &le(&[0, 1, 2, 3, 4, 5]),
        )
        .expect("dataset");
    writer.build(&file.0).expect("build");

    let mut editor = FileEditor::open(&file.0).expect("editor");
    for row in 3..200 {
        editor
            .append("g/log", &le(&[2 * row, 2 * row + 1]))
            .expect("append");
    }
    assert_eq!(file.ints("g/log"), (0..400).collect::<Vec<_>>());
    let ranges = [10..12, 0..1];
    editor
        .write_dataset_slice("g/log", &ranges, &le(&[-1, -2]))
        .expect("write");
    editor.sync().expect("sync");
    let mut want: Vec<i32> = (0..400).collect();
    (want[20], want[22]) = (-1, -2);
    assert_eq!(file.ints("g/log"), want);
}

#[test]
fn old_layouts_are_supported() {
    for name in ["layout_v1.h5", "layout_v2.h5"] {
        let file = Copy::of(name, "old");
        let mut editor = FileEditor::open(&file.0).expect(name);
        editor
            .write_dataset_slice("contig", &[1..3], &le(&[7, 8]))
            .expect(name);
        editor
            .write_dataset_slice("never", &[1..2], &le(&[5]))
            .expect(name);
        editor
            .write_dataset_slice("chunk", &[3..5], &le(&[7, 8]))
            .expect(name);
        assert_eq!(file.ints("contig"), [0, 7, 8, 3, 4, 5], "{name}");
        assert_eq!(file.ints("never"), [9, 5, 9], "{name}");
        assert_eq!(file.ints("chunk"), [0, 1, 2, 7, 8, 5, 6, 7, 8, 9], "{name}");
    }
}

/// The call fails with the error that `expected` accepts, and the file stays
/// the same to the byte.
fn refuse(
    file: &Copy,
    what: &str,
    expected: fn(&OxiH5Error) -> bool,
    work: impl FnOnce(&mut FileEditor) -> Result<(), OxiH5Error>,
) {
    let before = file.bytes();
    let result = FileEditor::open(&file.0).and_then(|mut editor| work(&mut editor));
    let error = result.expect_err(what);
    assert!(expected(&error), "{what}: {error}");
    assert!(file.bytes() == before, "{what}: the file has changed");
}

#[test]
fn what_cannot_be_done_leaves_the_file_unchanged() {
    let format = |e: &OxiH5Error| matches!(e, OxiH5Error::Format(_));
    let unsupported = |e: &OxiH5Error| matches!(e, OxiH5Error::NotImplemented(_));
    let missing = |e: &OxiH5Error| matches!(e, OxiH5Error::NotFound(_));

    let file = Copy::of("reader_gaps_v110.h5", "refuse");
    refuse(&file, "no dataset", missing, |e| e.append("nothing", &[]));
    refuse(&file, "smaller", format, |e| {
        e.extend_dataset("implicit", &[4, 3])
    });
    refuse(&file, "beyond the maximum", format, |e| {
        e.extend_dataset("implicit", &[7, 4])
    });
    refuse(&file, "another rank", format, |e| {
        e.extend_dataset("implicit", &[4])
    });
    refuse(&file, "part of a row", format, |e| {
        e.append("implicit", &[0; 5])
    });
    refuse(&file, "outside", format, |e| {
        e.write_dataset_slice("implicit", &[0..5, 0..1], &[0; 20])
    });
    refuse(&file, "too little data", format, |e| {
        e.write_dataset_slice("implicit", &[0..2, 0..1], &[0; 4])
    });
    refuse(&file, "not chunked", format, |e| {
        e.extend_dataset("part_0", &[3, 3])
    });
    refuse(&file, "external", unsupported, |e| {
        e.write_dataset_slice("raw", &[0..1], &[0; 4])
    });
    refuse(&file, "virtual", unsupported, |e| {
        e.write_dataset_slice("virtual", &[0..1, 0..1], &[0; 4])
    });

    let file = Copy::of("vlen_str_chunked.h5", "refuse");
    let names = oxih5::open(&file.0).expect("open").dataset_names();
    for name in names.expect("names") {
        refuse(&file, "variable length", unsupported, |e| {
            e.write_dataset_slice(&name, &[0..1], &[0; 16])
        });
    }

    let file = Copy::of("free_space_persist.h5", "refuse");
    refuse(
        &file,
        "recorded free space",
        |e| e.to_string().contains("free space"),
        |_| Ok(()),
    );

    let file = Copy::of("free_space_page.h5", "refuse");
    refuse(
        &file,
        "pages",
        |e| e.to_string().contains("in pages"),
        |_| Ok(()),
    );
    let read = oxih5::open(&file.0).expect("open");
    let extension = read.superblock_extension().expect("extension");
    assert_eq!(extension.and_then(|e| e.file_space_strategy), Some(1));

    // The mark of a program that writes to the file, or was stopped doing it.
    let file = Copy::of("reader_gaps_latest.h5", "refuse");
    let mut bytes = file.bytes();
    assert_eq!(bytes[8], 3);
    bytes[11] = 1;
    let sum = oxih5_format::checksum::metadata_checksum(&bytes[..44]);
    bytes[44..48].copy_from_slice(&sum.to_le_bytes());
    std::fs::write(&file.0, bytes).expect("write");
    refuse(
        &file,
        "open elsewhere",
        |e| e.to_string().contains("open for writing"),
        |_| Ok(()),
    );
}

/// Integers of 12 bits, which begin at bit 2 of an element: written as they
/// are read, whatever the byte order.
#[test]
fn integers_of_reduced_precision_are_converted() {
    for (order, name) in [(ByteOrder::Little, "le"), (ByteOrder::Big, "be")] {
        let file = Copy(Copy::path(&format!("reduced_{name}.h5")));
        let mut writer = FileWriter::new();
        let values = NumericValues::I16(&[1, -2, 3, -2048, 2047]);
        writer
            .write_dataset_with_precision("x", values, order, 12, 2, &[5])
            .expect("dataset");
        writer.set_max_shape("x", &[None]).expect("max shape");
        writer.set_chunking("x", &[4]).expect("chunks");
        writer.set_nbit("x").expect("n-bit");
        writer.build(&file.0).expect("build");

        let bytes = |v: i16| match order {
            ByteOrder::Little => v.to_le_bytes(),
            _ => v.to_be_bytes(),
        };
        let mut editor = FileEditor::open(&file.0).expect("editor");
        editor
            .append("x", &[bytes(-7), bytes(700)].concat())
            .expect("append");
        editor
            .write_dataset_slice("x", &[1..2], &bytes(-1))
            .expect("write");
        let before = file.bytes();
        let e = editor.append("x", &bytes(2048)).expect_err("13 bits");
        assert!(e.to_string().contains("precision"), "{e}");
        assert_eq!(file.bytes(), before);

        let read = oxih5::open(&file.0).expect("open").dataset("x");
        let read = read.expect("x").as_i16().expect("i16");
        assert_eq!(read, [1, -1, 3, -2048, 2047, -7, 700], "{name}");
    }
}

/// A chunk that szip would enlarge is stored without it.
#[cfg(feature = "szip")]
#[test]
fn szip_chunks_are_written() {
    let file = Copy(Copy::path("szip.h5"));
    let mut writer = FileWriter::new();
    let coding = oxih5::SzipCoding::NearestNeighbor;
    let zeros = le(&[0; 64]);
    writer
        .create_dataset_unlimited("x", &[64], &[64], &i32_type(), &zeros)
        .expect("dataset");
    writer.set_szip("x", coding, 8).expect("szip");
    writer.build(&file.0).expect("build");

    let smooth: Vec<i32> = (0..64).collect();
    let mut state = 1u32;
    let rough: Vec<i32> = (0..64)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state ^ (state >> 15)) as i32
        })
        .collect();
    let mut editor = FileEditor::open(&file.0).expect("editor");
    editor.append("x", &le(&smooth)).expect("append");
    editor.append("x", &le(&rough)).expect("append");
    assert_eq!(file.ints("x"), [vec![0; 64], smooth, rough].concat());
    let read = oxih5::open(&file.0).expect("open");
    let masks: Vec<u32> = read
        .chunk_locations("x")
        .expect("chunks")
        .iter()
        .map(|c| c.filter_mask)
        .collect();
    assert_eq!(masks, [0, 0, 1]);
}
