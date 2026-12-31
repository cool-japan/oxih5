//! The scale-offset, n-bit and szip filters against libhdf5: the parameters and
//! every byte of the chunks have to be those it writes for the same data.
//!
//! Skipped where Python, h5py or (for szip, which h5py is built without)
//! netCDF4 is missing; the modules' own tests have a few fixed chunks.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use oxih5_format::{nbit, scaleoffset};

/// Lines of `name=value;…` that a Python script prints, `None` without Python
/// or the modules it needs.
fn cases(script: &str, what: &str) -> Option<Vec<Case>> {
    let dir = std::env::temp_dir().join(format!("oxih5_bytes_{}_{what}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(dir.join("cases.h5"))
        .output();
    let _ = std::fs::remove_dir_all(&dir);
    let Ok(output) = output else {
        eprintln!("python3 not found, skipping {what}");
        return None;
    };
    let errors = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        if errors.contains("ModuleNotFoundError") || errors.contains("ImportError") {
            eprintln!("skipping {what}: {errors}");
            return None;
        }
        panic!("{what}: {errors}");
    }
    let text = String::from_utf8(output.stdout).unwrap();
    let cases: Vec<Case> = text
        .lines()
        .map(|line| {
            Case(
                line.split(';')
                    .map(|part| part.split_once('=').unwrap())
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .collect(),
            )
        })
        .collect();
    assert!(cases.len() > 20, "{what}: {} cases", cases.len());
    Some(cases)
}

struct Case(std::collections::HashMap<String, String>);

impl Case {
    fn text(&self, key: &str) -> &str {
        &self.0[key]
    }

    fn number(&self, key: &str) -> usize {
        self.text(key).parse().unwrap()
    }

    fn numbers(&self, key: &str) -> Vec<u32> {
        let list = self.text(key).split(',').filter(|s| !s.is_empty());
        list.map(|s| s.parse().unwrap()).collect()
    }

    fn bytes(&self, key: &str) -> Vec<u8> {
        let hex = self.text(key).as_bytes().chunks(2);
        hex.map(|h| u8::from_str_radix(std::str::from_utf8(h).unwrap(), 16).unwrap())
            .collect()
    }
}

const SCALEOFFSET: &str = r#"
import sys, h5py, numpy as np
rng = np.random.default_rng(7)
f = h5py.File(sys.argv[1], 'w')
def emit(a, factor, fill, exact=1):
    name = str(len(f))
    d = f.create_dataset(name, data=a, chunks=a.shape, scaleoffset=factor, fillvalue=fill)
    f.flush()
    mask, chunk = d.id.read_direct_chunk((0,) * a.ndim)
    assert mask == 0
    t = a.dtype
    params = d.id.get_create_plist().get_filter(0)[2]
    print(f"kind={t.kind};size={t.itemsize};be={int(t.byteorder == '>')};factor={factor};"
          f"fill={'' if fill is None else np.array(fill, t).tobytes().hex()};exact={exact};"
          f"params={','.join(map(str, params))};data={a.tobytes().hex()};chunk={chunk.hex()}")
for order in '<>':
    for kind in 'iu':
        for size in (1, 2, 4, 8):
            t = np.dtype(f'{order}{kind}{size}')
            lo, hi = np.iinfo(t).min, np.iinfo(t).max
            full = size * 8
            for width in (0, 1, 3, full // 2, full - 1, full):
                span = 2 ** width - 1
                base = int(rng.integers(lo, hi - span, dtype=t.newbyteorder('='), endpoint=True))
                a = np.array([base + int(rng.integers(0, span, dtype='u8', endpoint=True)) for _ in range(13)], t)
                for fill in (None, a[3]):
                    for factor in (0, 1, full // 2, full):
                        emit(a, factor, fill)
            # Ranges at the limit of what fits.
            for gap in range(5):
                emit(np.array([lo, hi - gap, lo + 1], t), 0, None)
                emit(np.array([lo, hi - gap, lo + 1], t), 0, lo + 1)
            emit(np.array([0], t), 0, None)
            emit(np.array([5] * 4, t), 0, 5)
    for size in (4, 8):
        t = np.dtype(f'{order}f{size}')
        for digits in (0, 1, 2, 3, 6):
            for scale in (1e-3, 1, 1e3, 1e6, 1e12):
                a = (rng.normal(size=17) * scale).astype(t)
                a[5] = 0
                for fill in (None, a[2]):
                    emit(a, digits, fill, 0)
        emit(np.array([1.25, 2.5, -3.75, 0], t), 2, 2.5)
        emit(np.array([1.25] * 3, t), 2, None)
        emit(np.array([1.25, 1e30, -np.inf], t), 2, None)
        emit(np.array([7], t), 0, None)
        emit(np.array([7, 7], t), 0, 7)
        emit(np.array([0, 2.0 ** (size * 8 - 1)], t), 0, None)
"#;

#[test]
fn scaleoffset_writes_the_bytes_of_libhdf5() {
    let Some(cases) = cases(SCALEOFFSET, "scaleoffset") else {
        return;
    };
    let (mut floats, mut rounded) = (0, 0);
    for case in &cases {
        let (size, big_endian) = (case.number("size"), case.number("be") == 1);
        let element = match case.text("kind") {
            "f" => scaleoffset::Element::Float { size, big_endian },
            kind => scaleoffset::Element::Integer {
                size,
                signed: kind == "i",
                big_endian,
            },
        };
        let (data, fill) = (case.bytes("data"), case.bytes("fill"));
        let params = scaleoffset::client_data(
            element,
            case.number("factor") as u32,
            data.len() / size,
            (!fill.is_empty()).then_some(&fill),
        )
        .unwrap();
        assert_eq!(params, case.numbers("params"));
        let (got, want) = (
            scaleoffset::encode(&data, &params).unwrap(),
            case.bytes("chunk"),
        );
        floats += usize::from(case.text("kind") == "f");
        if got != want && case.number("exact") == 0 {
            // A libhdf5 compiled with fused operations rounds a few to the next
            // number.
            assert_eq!(got[..21], want[..21], "{params:?}");
            assert_eq!(got.len(), want.len(), "{params:?}");
            let steps = |chunk: &[u8]| -> Vec<u128> {
                let bits = usize::from(chunk[0]);
                (0..data.len() / size)
                    .map(|i| {
                        (i * bits..(i + 1) * bits).fold(0, |acc, at| {
                            acc << 1 | u128::from(chunk[21 + at / 8] >> (7 - at % 8) & 1)
                        })
                    })
                    .collect()
            };
            let mut pairs = steps(&got).into_iter().zip(steps(&want));
            // Large numbers have the rounding error of the float they come
            // from, and libhdf5 lets the smallest wrap to below zero.
            let digits = if size == 4 { 21 } else { 50 };
            let all = 1u128 << got[0];
            let error = 1.max(all >> digits);
            let close = |a: u128, b: u128| a.abs_diff(b).min(all - a.abs_diff(b)) <= error;
            assert!(pairs.all(|(a, b)| close(a, b)), "{params:?}");
            rounded += 1;
            continue;
        }
        assert_eq!(got, want, "{element:?} {params:?} {}", case.text("data"));
    }
    eprintln!(
        "{} chunks, {rounded} of {floats} float chunks rounded differently",
        cases.len()
    );
    assert!(rounded * 8 <= floats, "{rounded} of {floats}");
}

const NBIT: &str = r#"
import sys, h5py, numpy as np
from h5py import h5t, h5p, h5s, h5d, h5z
rng = np.random.default_rng(3)
f = h5py.File(sys.argv[1], 'w')
def emit(t, raw):
    p = h5p.create(h5p.DATASET_CREATE)
    count = len(raw) // t.get_size()
    p.set_chunk((count,))
    p.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL)
    d = h5d.create(f.id, str(len(f)).encode(), t, h5s.create_simple((count,)), p)
    a = np.frombuffer(raw, dtype=f'V{t.get_size()}')
    d.write(h5s.ALL, h5s.ALL, a, t)
    f.flush()
    mask, chunk = d.read_direct_chunk((0,))
    assert mask == 0
    params = d.get_create_plist().get_filter(0)[2]
    print(f"type={t.encode()[2:].hex()};count={count};params={','.join(map(str, params))};"
          f"data={raw.hex()};chunk={chunk.hex()}")
def reduced(t, precision, offset):
    t = t.copy(); t.set_precision(precision); t.set_offset(offset); return t
bases = [h5t.STD_I8LE, h5t.STD_U8BE] + [getattr(h5t, f'STD_{s}{n}{o}') for s in 'IU' for n in (16, 32, 64) for o in ('LE', 'BE')]
types = []
for t in bases:
    bits = t.get_size() * 8
    for precision, offset in ((1, 0), (bits - 1, 1), (bits // 2, 3), (bits // 2, bits // 2), (bits, 0), (5, 2)):
        # Since 2.0, libhdf5 refuses types that would fit into half their size.
        if t.get_size() == 1 or 2 * (precision + offset) >= bits:
            types.append(reduced(t, precision, offset))
types += [h5t.IEEE_F32LE, h5t.IEEE_F64BE, h5t.STD_B16LE, h5t.py_create(np.dtype('S5')), h5t.py_create(np.dtype(bool), logical=True)]
o = h5t.create(h5t.OPAQUE, 6); o.set_tag(b'tag'); types.append(o)
small, wide = reduced(h5t.STD_I16LE, 11, 3), reduced(h5t.STD_U32BE, 20, 5)
types += [h5t.array_create(small, (2, 3)), h5t.array_create(h5t.STD_I16LE, (3,)), h5t.array_create(types[-2], (2,))]
def record(size, *members):
    t = h5t.create(h5t.COMPOUND, size)
    for i, (at, m) in enumerate(members): t.insert(b'member%d' % i, at, m)
    return t
inner = record(8, (0, small), (4, wide))
types += [record(16, (0, h5t.STD_I32LE), (8, h5t.IEEE_F64LE)), inner,
          record(23, (1, wide), (5, types[-6]), (10, inner), (18, h5t.STD_I8LE)),
          record(300, (0, small), (256, h5t.array_create(inner, (3,))))]
for t in types:
    for count in (1, 8, 13):
        # Bits outside the precision and bytes outside members are lost, so they are zero.
        a = np.zeros(count, f'V{t.get_size()}')
        raw = rng.integers(0, 256, count * t.get_size(), dtype='u1').tobytes()
        if t.get_class() == h5t.INTEGER:
            v = [((x & ((1 << t.get_precision()) - 1)) << t.get_offset()) for x in rng.integers(0, 2**63, count).tolist()]
            raw = b''.join(x.to_bytes(t.get_size(), 'little' if t.get_order() == h5t.ORDER_LE else 'big') for x in v)
        emit(t, raw)
"#;

#[test]
fn nbit_writes_the_bytes_of_libhdf5() {
    let Some(cases) = cases(NBIT, "nbit") else {
        return;
    };
    for case in &cases {
        let params = nbit::client_data(&case.bytes("type"), case.number("count")).unwrap();
        assert_eq!(params, case.numbers("params"), "{}", case.text("type"));
        let got = nbit::encode(&case.bytes("data"), &params).unwrap();
        assert_eq!(got, case.bytes("chunk"), "{params:?} {}", case.text("data"));
    }
}

#[cfg(feature = "szip")]
const SZIP: &str = r#"
import sys, h5py, netCDF4, numpy as np
if not netCDF4.__has_szip_support__: raise ImportError('netCDF4 without szip')
rng = np.random.default_rng(5)
cases = []
def smooth(shape, t):
    n = int(np.prod(shape))
    return np.cumsum(rng.integers(-3, 4, n)).reshape(shape)
makers = [
    smooth,
    lambda shape, t: np.zeros(shape),
    lambda shape, t: np.where(rng.random(shape) < .02, rng.integers(0, 100, shape), 0),
    lambda shape, t: np.where(rng.random(shape) < .001, 9, 5),
    lambda shape, t: rng.integers(0, 40, shape),
    lambda shape, t: rng.integers(0, 2 ** 31, shape),
]
shapes = [(32,), (100,), (7, 50), (300, 5), (3, 5000), (2, 3, 33), (9000,), (129, 64), (4097, 2)]
types = ['u1', 'i1', '<i2', '>u2', '<i4', '>i4', '<i8', '>f8', '<f4', '>f4']
for i, shape in enumerate(shapes):
    for j, t in enumerate(types):
        for k, make in enumerate(makers):
            ppb = (8, 16, 32, 10, 2, 30)[(i + j + k) % 6]
            cases.append((shape, t, make(shape, t).astype(t), ppb, ('nn', 'ec')[(i + k) % 2]))
for n, (shape, t, a, ppb, coding) in enumerate(cases):
    path = sys.argv[1]
    d = netCDF4.Dataset(path, 'w')
    for i, s in enumerate(shape): d.createDimension(f'd{i}', s)
    v = d.createVariable('v', a.dtype.newbyteorder('='), [f'd{i}' for i in range(len(shape))], compression='szip',
                         szip_coding=coding, szip_pixels_per_block=ppb, chunksizes=shape,
                         endian='big' if t[0] == '>' else 'little', fill_value=False)
    v.set_auto_mask(False)
    v[...] = a.astype(a.dtype.newbyteorder('='))
    d.close()
    with h5py.File(path) as f:
        mask, chunk = f['v'].id.read_direct_chunk((0,) * len(shape))
        params = f['v'].id.get_create_plist().get_filter(0)[2]
        print(f"nn={int(coding == 'nn')};ppb={ppb};size={a.itemsize};be={int(t[0] == '>')};mask={mask};"
              f"shape={','.join(map(str, shape))};params={','.join(map(str, params))};"
              f"data={a.tobytes().hex()};chunk={chunk.hex()}")
"#;

#[cfg(feature = "szip")]
#[test]
fn szip_writes_the_bytes_of_libhdf5() {
    use oxih5_core::{FilterInfo, FilterPipeline};
    use oxih5_format::{filters, szip};

    let Some(cases) = cases(SZIP, "szip") else {
        return;
    };
    let mut skipped = 0;
    for case in &cases {
        let shape: Vec<usize> = case.numbers("shape").iter().map(|&n| n as usize).collect();
        let size = case.number("size");
        let pixel = szip::Pixel {
            size,
            // netCDF4 gives single bytes the order of the machine.
            big_endian: case.number("be") == 1 && size > 1,
            precision: size * 8,
            offset: 0,
        };
        let params = szip::client_data(
            case.number("nn") == 1,
            case.number("ppb") as u32,
            pixel,
            &shape,
        )
        .unwrap();
        let what = format!("{params:?} {shape:?}");
        assert_eq!(params, case.numbers("params"), "{what}");
        let (data, want) = (case.bytes("data"), case.bytes("chunk"));
        let pipeline = FilterPipeline {
            filters: vec![FilterInfo {
                id: 4,
                name: None,
                flags: 1,
                client_data: params.clone(),
            }],
        };
        let mask = case.number("mask") as u32;
        let read =
            filters::apply_pipeline_sized(&want, &pipeline, mask, size, Some(data.len())).unwrap();
        assert!(read == data, "decoding {what}");
        match szip::encode(&data, &params).unwrap() {
            Some(got) => assert!(mask == 0 && got == want, "{what} mask {mask}"),
            None => {
                assert_eq!(mask, 1, "{what}");
                skipped += 1;
            }
        }
    }
    eprintln!("{} chunks, {skipped} too large for the filter", cases.len());
    assert!(skipped > 0);
}
