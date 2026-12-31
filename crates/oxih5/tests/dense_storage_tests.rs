//! Dense links and attributes, judged by libhdf5.
//!
//! Every file is opened by h5py, which looks up each name in the index and
//! compares each value, then adds to it, deletes from it, copies it and empties
//! it (`dense_storage.py`). What libhdf5 made of the file at each step is read
//! back here. The h5py part is skipped when Python or h5py is missing.

use std::path::{Path, PathBuf};
use std::process::Command;

use oxih5::{FileWriter, OxiH5Error};
use oxih5_core::Link;
use oxih5_format::context::ParseContext;
use oxih5_format::{group, header, superblock};

/// A directory of its own that disappears with the test.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("oxih5_dense_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        Self(dir)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().expect("UTF-8 path").to_string()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run Python; `None` when Python or h5py is missing.
fn python(args: &[&str]) -> Option<String> {
    let probe = Command::new("python3").args(["-c", "import h5py"]).output();
    if !probe.is_ok_and(|out| out.status.success()) {
        eprintln!("h5py not available, skipped");
        return None;
    }
    let out = Command::new("python3").args(args).output().expect("run");
    assert!(
        out.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

type Rows = Vec<Vec<String>>;

fn read_manifest(path: &str) -> Rows {
    std::fs::read_to_string(path)
        .expect("manifest")
        .lines()
        .map(|line| line.split('\t').map(str::to_string).collect())
        .collect()
}

fn address_of(bytes: &[u8], f: &oxih5::File, object: &str) -> u64 {
    match object {
        "/" => {
            superblock::parse(bytes)
                .expect("superblock")
                .root_object_header_address
        }
        _ => f.header_addr_of(object).expect("object"),
    }
}

fn links_here(path: &str, object: &str) -> Rows {
    let bytes = std::fs::read(path).expect("read");
    let f = oxih5::open(path).expect("open");
    let address = address_of(&bytes, &f, object);
    let links = group::list_new_style_links(&bytes, address, &ParseContext::default_v0());
    let mut links = links.expect("links");
    links.sort_by_key(|l| l.creation_order);
    links
        .into_iter()
        .map(|l| {
            let [kind, a, b] = match l.link {
                Link::Hard { address } => {
                    let value = f.dataset_at(address).expect("dataset").as_i64();
                    ["hard".into(), value.expect("i64")[0].to_string(), "".into()]
                }
                Link::Soft { path } => ["soft".into(), path, "".into()],
                Link::External { file, path } => ["external".into(), file, path],
                other => panic!("{other:?}"),
            };
            vec![l.name, kind, a, b]
        })
        .collect()
}

fn attrs_here(path: &str, object: &str) -> Rows {
    let bytes = std::fs::read(path).expect("read");
    let f = oxih5::open(path).expect("open");
    let address = address_of(&bytes, &f, object);
    f.attrs_of(address)
        .expect("attributes")
        .into_iter()
        .map(|a| {
            let hex = a.data.iter().map(|b| format!("{b:02x}")).collect();
            vec![a.name, hex]
        })
        .collect()
}

/// Compare the file with `want` in both readers, and have libhdf5 edit it.
fn judge(kind: &str, path: &str, object: &str, want: &Rows, tracked: bool, edit: bool) {
    let here = |path: &str| match kind {
        "links" => links_here(path, object),
        _ => attrs_here(path, object),
    };
    let compare = |path: &str, want: &Rows| {
        let (mut got, mut want) = (here(path), want.clone());
        if !tracked {
            got.sort();
            want.sort();
        }
        assert_eq!(got.len(), want.len(), "{path}");
        for (got, want) in got.iter().zip(&want) {
            assert!(got == want, "{path}: {:.80?} for {:.80?}", got, want);
        }
    };
    compare(path, want);
    if kind == "links" {
        // By path, which goes through the index; a sample, as each does anew.
        let f = oxih5::open(path).expect("open");
        for row in want.iter().step_by(want.len() / 20 + 1) {
            let found = f.dataset(&format!("{object}/{}", row[0]));
            if row[1] == "hard" {
                let value = found.expect("dataset").as_i64().expect("i64")[0];
                assert_eq!(value.to_string(), row[2]);
            }
        }
    }

    let manifest = format!("{path}.manifest");
    let text: String = want.iter().map(|row| row.join("\t") + "\n").collect();
    std::fs::write(&manifest, text).expect("manifest");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/dense_storage.py");
    let mut args = vec![
        script.to_str().expect("UTF-8 path"),
        kind,
        path,
        object,
        &manifest,
        if tracked { "tracked" } else { "untracked" },
    ];
    if edit {
        args.push("edit");
    }
    if python(&args).is_some() && edit {
        for step in ["inserted", "halved", "refilled", "few"] {
            let path = format!("{path}.{step}");
            compare(&path, &read_manifest(&format!("{path}.manifest")));
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Order {
    Untracked,
    Tracked,
    Indexed,
}

/// Write a group with hard, soft and external links of the given names.
fn write_links(path: &str, names: &[String], order: Order) -> Rows {
    let mut w = FileWriter::new();
    for i in 0..3 {
        w.write_dataset_i64(&format!("value{i}"), &[i], &[])
            .expect("value");
    }
    w.create_group("g").expect("group");
    match order {
        Order::Untracked => w.set_link_storage("g"),
        Order::Tracked => w.set_track_order("g"),
        Order::Indexed => w.set_creation_order_indexed("g"),
    }
    .expect("storage");
    let mut rows = Rows::new();
    for (i, name) in names.iter().enumerate() {
        let link = format!("g/{name}");
        let row = match i % 4 {
            0 => {
                let value = i as i64;
                w.write_dataset_i64(&link, &[value], &[]).expect("dataset");
                ["hard".to_string(), value.to_string(), String::new()]
            }
            1 => {
                w.create_hard_link(&link, &format!("value{}", i % 3))
                    .expect("alias");
                ["hard".to_string(), (i % 3).to_string(), String::new()]
            }
            2 => {
                w.create_soft_link(&link, &format!("/elsewhere/{i}"))
                    .expect("soft");
                ["soft".into(), format!("/elsewhere/{i}"), String::new()]
            }
            _ => {
                w.create_external_link(&link, "other.h5", &format!("/{i}"))
                    .expect("external");
                ["external".into(), "other.h5".into(), format!("/{i}")]
            }
        };
        rows.push(std::iter::once(name.clone()).chain(row).collect());
    }
    w.build(path).expect("build");
    rows
}

fn numbered(count: usize) -> Vec<String> {
    // Neither the order of the names nor that of their hashes.
    (0..count)
        .map(|i| format!("link{:05}", i * 7919 % 100_003))
        .collect()
}

fn check_links(name: &str, names: &[String], orders: &[Order]) {
    let dir = TempDir::new(name);
    for (i, &order) in orders.iter().enumerate() {
        let path = dir.file(&format!("{i}.h5"));
        let rows = write_links(&path, names, order);
        judge("links", &path, "g", &rows, order != Order::Untracked, true);
    }
}

const ALL: [Order; 3] = [Order::Untracked, Order::Tracked, Order::Indexed];

#[test]
fn nine_links() {
    check_links("links9", &numbered(9), &ALL);
}

#[test]
fn eight_links_stay_in_the_header() {
    check_links("links8", &numbered(8), &ALL);
}

#[test]
fn a_hundred_links() {
    check_links("links100", &numbered(100), &ALL);
}

#[test]
fn five_thousand_links() {
    check_links("links5000", &numbered(5000), &ALL);
}

/// Deep enough for nested indirect blocks and a tree of depth 3.
#[test]
fn forty_thousand_links() {
    let dir = TempDir::new("links40000");
    let path = dir.file("a.h5");
    let names = numbered(40_000);
    let mut w = FileWriter::new();
    w.set_creation_order_indexed("/").expect("root");
    let mut rows = Rows::new();
    for (i, name) in names.iter().enumerate() {
        w.create_soft_link(name, &format!("/{i}")).expect("link");
        rows.push(vec![
            name.clone(),
            "soft".into(),
            format!("/{i}"),
            String::new(),
        ]);
    }
    w.build(&path).expect("build");
    judge("links", &path, "/", &rows, true, true);
}

/// Names of up to 60 KiB: objects that skip the small blocks of the heap, and
/// huge objects beside it.
#[test]
fn links_with_long_names() {
    let name = |i: usize, len: usize| format!("{i:04}{}", "n".repeat(len));
    let skipping: Vec<String> = (0..60).map(|i| name(i, 3900)).collect();
    check_links("skipping", &skipping, &ALL);
    let huge: Vec<String> = (0..12).map(|i| name(i, 60_000)).collect();
    check_links("huge", &huge, &ALL);
    let mixed: Vec<String> = (0..300).map(|i| name(i, i * 7919 % 9000)).collect();
    check_links("mixed", &mixed, &ALL);
}

/// A single link can be too long for the object header.
#[test]
fn one_link_over_64_kib_is_stored_densely() {
    let names = vec!["a".to_string(), "b".repeat(65_530), "c".repeat(100_000)];
    check_links("oversized", &names, &ALL);
}

/// Names of equal hash are told apart by comparing them.
#[test]
fn names_with_colliding_hashes() {
    let pairs = [
        ("k0030504", "k0279451"),
        ("k0083679", "k0282682"),
        ("k0147678", "k0225135"),
        ("k0187575", "k0213882"),
        ("k0227720", "k0355213"),
        ("k0388999", "k0389264"),
    ];
    for (a, b) in pairs {
        let hash = oxih5_format::checksum::link_name_hash;
        assert_eq!(hash(a), hash(b));
    }
    let names: Vec<String> = pairs
        .iter()
        .flat_map(|(a, b)| [b.to_string(), a.to_string()])
        .collect();
    check_links("collisions", &names, &ALL);

    let dir = TempDir::new("attr_collisions");
    for (i, order) in ALL.into_iter().enumerate() {
        let path = dir.file(&format!("{i}.h5"));
        let mut w = FileWriter::new();
        w.create_group("g").expect("group");
        let rows = add_attrs(&mut w, "g", &names, order);
        w.build(&path).expect("build");
        judge("attrs", &path, "g", &rows, order != Order::Untracked, true);
    }
}

// ---------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------

fn hex(bytes: impl IntoIterator<Item = u8>) -> String {
    bytes.into_iter().map(|b| format!("{b:02x}")).collect()
}

/// Give `object` attributes of several kinds and sizes, in dense storage.
fn add_attrs(w: &mut FileWriter, object: &str, names: &[String], order: Order) -> Rows {
    w.set_dense_attributes(object).expect("dense");
    match order {
        Order::Untracked => {}
        Order::Tracked => {
            w.set_track_attribute_order(object).expect("tracked");
        }
        Order::Indexed => {
            w.set_attribute_order_indexed(object).expect("indexed");
        }
    }
    let mut rows = Rows::new();
    for (i, name) in names.iter().enumerate() {
        let value = match i % 4 {
            0 => {
                w.write_i64_attr(object, name, i as i64).expect("i64");
                hex((i as i64).to_le_bytes())
            }
            1 => {
                let text = format!("text {i}");
                w.write_string_attr(object, name, &text).expect("string");
                hex(text.into_bytes())
            }
            2 => {
                // Now and then over 4096 bytes, which makes a huge object.
                let len = if i % 50 == 2 { 600 } else { i % 13 + 1 };
                let values: Vec<f64> = (0..len).map(|k| (i + k) as f64).collect();
                w.write_f64_array_attr(object, name, &values).expect("f64");
                hex(values.iter().flat_map(|v| v.to_le_bytes()))
            }
            _ => {
                w.write_u16_attr(object, name, i as u16).expect("u16");
                hex((i as u16).to_le_bytes())
            }
        };
        rows.push(vec![name.clone(), value]);
    }
    rows
}

fn check_attrs(name: &str, count: usize, object: &str, orders: &[Order]) {
    let dir = TempDir::new(name);
    for (i, &order) in orders.iter().enumerate() {
        let path = dir.file(&format!("{i}.h5"));
        let mut w = FileWriter::new();
        let data: Vec<i32> = (0..1000).collect();
        w.create_group("old/inner").expect("group");
        w.create_group("new").expect("group");
        w.set_link_storage("new").expect("link storage");
        for dataset in ["contiguous", "compact", "chunked", "filtered"] {
            w.write_dataset_i32(dataset, &data, &[10, 100])
                .expect("dataset");
            w.write_dataset_i32(&format!("new/{dataset}"), &data, &[1000])
                .expect("dataset");
        }
        w.set_compact("compact").expect("compact");
        w.set_chunking("chunked", &[5, 30]).expect("chunked");
        w.set_shuffle("filtered").expect("shuffle");
        w.set_deflate("filtered", 6).expect("deflate");
        w.create_hard_link("alias", "contiguous").expect("alias");
        let rows = add_attrs(&mut w, object, &numbered(count), order);
        w.build(&path).expect("build");
        judge(
            "attrs",
            &path,
            object,
            &rows,
            order != Order::Untracked,
            true,
        );

        // The rest of the object is as it would be without dense attributes.
        let f = oxih5::open(&path).expect("open");
        for dataset in ["contiguous", "compact", "chunked", "filtered", "alias"] {
            assert_eq!(
                f.dataset(dataset).expect(dataset).as_i32().expect("i32"),
                data
            );
        }
        python(&[
            "-c",
            "import h5py, numpy as np, sys
f = h5py.File(sys.argv[1], 'r+')
want = np.arange(1000).reshape(10, 100)
for n in ('contiguous', 'compact', 'chunked', 'filtered', 'alias'):
    assert (f[n][()] == want).all(), n
    assert (f['new/' + n][()] == want.ravel()).all() if n != 'alias' else True
assert sorted(f['new']) == ['chunked', 'compact', 'contiguous', 'filtered']
assert list(f['old']) == ['inner']
assert f['chunked'].chunks == (5, 30) and f['filtered'].compression == 'gzip'
f['old/x'] = f['new/x'] = f['filtered']
f['chunked'][3] = 7
assert h5py.h5o.get_info(f['contiguous'].id).rc == 2
del f['contiguous']
assert (f['alias'][()] == want).all()
assert h5py.h5o.get_info(f['alias'].id).rc == 1
f.close()
f = h5py.File(sys.argv[1], 'r')
assert (f['old/x'][()] == want).all() and (f['alias'][()] == want).all()",
            &path,
        ]);
    }
}

#[test]
fn nine_attributes_on_every_kind_of_object() {
    for (i, object) in [
        "/",
        "old",
        "old/inner",
        "new",
        "contiguous",
        "compact",
        "chunked",
        "filtered",
        "new/compact",
    ]
    .into_iter()
    .enumerate()
    {
        check_attrs(&format!("attrs9_{i}"), 9, object, &ALL[i % 3..=i % 3]);
    }
}

#[test]
fn few_attributes() {
    check_attrs("attrs3", 3, "contiguous", &ALL);
}

#[test]
fn two_hundred_attributes() {
    check_attrs("attrs200", 200, "filtered", &ALL);
    check_attrs("attrs200r", 200, "/", &ALL);
}

#[test]
fn five_thousand_attributes() {
    check_attrs(
        "attrs5000",
        5000,
        "new",
        &[Order::Untracked, Order::Indexed],
    );
}

/// The order alone does not move a few attributes out of the header.
#[test]
fn tracked_attributes_up_to_eight_stay_in_the_header() {
    let dir = TempDir::new("compact_order");
    for (indexed, count) in [(false, 8), (true, 8), (true, 0), (false, 9), (true, 9)] {
        let path = dir.file(&format!("{indexed}{count}.h5"));
        let mut w = FileWriter::new();
        w.write_dataset_i32("d", &[1, 2, 3], &[3]).expect("d");
        w.set_track_attribute_order("d").expect("tracked");
        if indexed {
            w.set_attribute_order_indexed("d").expect("indexed");
        }
        let mut rows = Rows::new();
        for i in 0..count {
            let name = format!("z{}", 9 - i);
            w.write_i64_attr("d", &name, i).expect("attribute");
            rows.push(vec![name, hex(i.to_le_bytes())]);
        }
        w.build(&path).expect("build");
        let bytes = std::fs::read(&path).expect("read");
        let address = oxih5::open(&path)
            .and_then(|f| f.header_addr_of("d"))
            .expect("address");
        let messages = header::parse_messages(&bytes, address).expect("messages");
        let compact = messages.iter().filter(|m| m.msg_type == 0x000C).count();
        assert_eq!(compact, if count > 8 { 0 } else { count as usize });
        judge("attrs", &path, "d", &rows, true, true);
    }
}

/// An attribute over 64 KiB needs no request, and changes only its object.
#[test]
fn an_attribute_over_64_kib_is_stored_densely_by_itself() {
    let dir = TempDir::new("large_attr");
    let large: Vec<u8> = (0..1 << 20).map(|i: u32| ((i * 7) >> 3) as u8).collect();
    for (i, object) in ["/", "g", "d"].into_iter().enumerate() {
        let path = dir.file(&format!("{i}.h5"));
        let mut w = FileWriter::new();
        w.create_group("g").expect("group");
        w.write_dataset_i32("d", &[1, 2, 3], &[3]).expect("d");
        w.write_i64_attr("g", "other", 1).expect("other");
        let mut rows = Rows::new();
        w.write_i64_attr(object, "small", 5).expect("small");
        rows.push(vec!["small".into(), hex(5i64.to_le_bytes())]);
        w.write_u8_array_attr(object, "large", &large)
            .expect("large");
        rows.push(vec!["large".into(), hex(large.iter().copied())]);
        if object == "g" {
            rows.push(vec!["other".into(), hex(1i64.to_le_bytes())]);
        }
        w.build(&path).expect("build");
        judge("attrs", &path, object, &rows, false, true);
    }

    // The largest message a version 1 header holds, and one byte more.
    let header_of = |len: usize| {
        let mut w = FileWriter::new();
        w.write_u8_array_attr("/", "a", &vec![1; len]).expect("a");
        w.build_to_vec().expect("build")[96]
    };
    let prefix = 8 + 8 + 16 + 24;
    assert_eq!(header_of(65_528 - prefix), 1);
    assert_eq!(header_of(65_528 - prefix + 1), b'O');
}

/// Values that are patched after the layout pass.
#[test]
fn references_in_dense_attributes_resolve() {
    let dir = TempDir::new("references");
    let path = dir.file("a.h5");
    let mut w = FileWriter::new();
    for name in ["lat", "lon", "data"] {
        w.write_dataset_f64(&format!("dims/{name}"), &[1.0, 2.0], &[2])
            .expect(name);
    }
    w.set_attribute_order_indexed("dims/data").expect("order");
    w.set_dense_attributes("dims/lat").expect("dense");
    w.write_obj_ref_list_attr("dims/data", "refs", &["/dims/lon", "dims"])
        .expect("refs");
    w.write_vlen_obj_ref_attr(
        "dims/data",
        "DIMENSION_LIST",
        &[
            vec!["dims/lat".to_string()],
            vec![],
            vec!["dims/lon".to_string(), "dims/lat".to_string()],
        ],
    )
    .expect("vlen");
    for i in 0..20 {
        w.write_i32_attr("dims/data", &format!("n{i}"), i)
            .expect("n");
    }
    w.write_ref_index_list_attr(
        "dims/lat",
        "REFERENCE_LIST",
        &[("dims/data".to_string(), 0)],
    )
    .expect("list");
    // Over 64 KiB of references.
    let many = vec!["dims/lon"; 10_000];
    w.write_obj_ref_list_attr("/", "many", &many).expect("many");
    w.build(&path).expect("build");

    let f = oxih5::open(&path).expect("open");
    let lon = f.header_addr_of("dims/lon").expect("lon");
    let root = f.root().expect("root");
    let root = root.attr_views().expect("root attributes");
    assert_eq!(root[0].as_object_refs().expect("refs"), vec![lon; 10_000]);
    let data = f.attr_views("dims/data").expect("data");
    let group = f.header_addr_of("dims").expect("dims");
    assert_eq!(data.len(), 22);
    assert_eq!(data[0].as_object_refs().expect("refs"), [lon, group]);

    python(&[
        "-c",
        "import h5py, sys
f = h5py.File(sys.argv[1], 'r')
d = f['dims/data'].attrs
assert [f[r].name for r in d['refs']] == ['/dims/lon', '/dims']
assert [[f[r].name for r in s] for s in d['DIMENSION_LIST']] == [['/dims/lat'], [], ['/dims/lon', '/dims/lat']]
assert [d['n%d' % i] for i in range(20)] == list(range(20))
assert list(d)[:3] == ['refs', 'DIMENSION_LIST', 'n0']
r = f['dims/lat'].attrs['REFERENCE_LIST']
assert f[r['dataset'][0]].name == '/dims/data' and r['dimension'][0] == 0
assert {f[r].name for r in f.attrs['many']} == {'/dims/lon'}
with h5py.File(sys.argv[1] + '.copy', 'w') as g:
    f.copy('dims', g, expand_refs=True)
    d = g['dims/data'].attrs
    assert d['n19'] == 19 and len(d) == 22
    assert len(d['DIMENSION_LIST'][2]) == 2",
        &path,
    ]);
}

#[test]
fn what_the_format_cannot_hold_is_refused_at_the_call() {
    let mut w = FileWriter::new();
    let refused = |r: Result<(), OxiH5Error>| {
        assert!(matches!(r, Err(OxiH5Error::Format(_))), "{r:?}");
    };
    refused(w.write_i32_attr("/", &"a".repeat(65_535), 1));
    w.write_i32_attr("/", &"a".repeat(65_534), 1)
        .expect("longest name");
    w.build_to_vec().expect("build");

    assert!(matches!(
        w.set_dense_attributes("nowhere"),
        Err(OxiH5Error::NotFound(_))
    ));
    assert!(matches!(
        w.set_creation_order_indexed("nowhere"),
        Err(OxiH5Error::NotFound(_))
    ));

    // A symbol table holds a longer soft link than a link message does.
    let refused = |r: Result<&mut FileWriter, OxiH5Error>| {
        assert!(matches!(r, Err(OxiH5Error::Format(_))));
    };
    let long = "t".repeat(65_536);
    let mut w = FileWriter::new();
    refused(w.create_external_link("x", &long[..60_000], &long[..5_534]));
    w.create_external_link("x", &long[..60_000], &long[..5_532])
        .expect("65535 bytes");
    refused(w.create_soft_link("s", &long));
    w.create_soft_link("s", &long[1..]).expect("65535 bytes");
    w.create_group("g").expect("group");
    w.create_soft_link("g/s", &long).expect("symbol table");
    refused(w.set_link_storage("g"));
    refused(w.set_track_order("g"));
    refused(w.set_creation_order_indexed("g"));
    refused(w.create_external_link("g/x", "f", "p"));
    w.build_to_vec().expect("build");
}
