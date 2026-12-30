//! What a plugin's floats come to on the CPU's run: each answer of
//! same.rs's beside what the operation is worth, and every place a plugin
//! may keep a float in. That a device answers as the CPU does is the
//! engine's to hold (gpu_engine's kernels/plugin/floats_tests.rs).

use crate::answer::held;
use crate::same::LIBRARY;
use crate::{Frame, Kernel, open, open_uncut};
use naga::back::{hlsl, msl, spv};

const ACROSS: i32 = 64;

/// A plugin that writes the bits of the float `answer` says, of the three
/// each pixel is handed: `a`, `b` and `c`.
fn answering(extra: &str, answer: &str) -> String {
    format!(
        "{extra}
fn handed(k: i32) -> f32 {{ let here = anicel_here(); return bitcast<f32>(anicel_row(k, here.x, here.y)); }}
@compute @workgroup_size(16, 16)
fn anicel_render(@builtin(global_invocation_id) at: vec3<u32>, @builtin(local_invocation_index) i: u32) {{
  let a = handed(0); let b = handed(1); let c = handed(2);
  {answer}
}}
fn anicel_reach() -> u32 {{ return 0u; }}
"
    )
}

/// `source` opened, and what a device is given of it read as the device
/// reads it and written as each platform's driver is given it.
///
/// 🚨naga took what its SPIR-V writer panics at, so a plugin that opened on
/// every machine here did not on a tablet ([`crate::same`]'s `called`).
pub(crate) fn opened(source: &str) -> Kernel {
    let kernel = open(source).unwrap_or_else(|refusal| panic!("refused: {refusal}\n{source}"));
    let given = naga::front::wgsl::parse_str(kernel.source()).unwrap_or_else(|error| panic!("{}", error.emit_to_string(kernel.source())));
    let info = crate::validated(&given, naga::valid::Capabilities::empty()).unwrap_or_else(|error| panic!("{}", error.emit_to_string(kernel.source())));
    spv::write_vec(&given, &info, &Default::default(), None).unwrap_or_else(|error| panic!("Vulkan: {error}\n{source}"));
    let metal = msl::Options { lang_version: (2, 4), ..Default::default() };
    msl::write_string(&given, &info, &metal, &Default::default()).unwrap_or_else(|error| panic!("Metal: {error}\n{source}"));
    let (options, whole) = (hlsl::Options { shader_model: hlsl::ShaderModel::V6_0, ..Default::default() }, Default::default());
    let mut written = String::new();
    let mut writer = hlsl::Writer::new(&mut written, &options, &whole);
    writer.write(&given, &info, None).unwrap_or_else(|error| panic!("D3D12: {error}\n{source}"));
    kernel
}

/// A run over `size`, handed no picture.
fn drawing<'a>(size: [i32; 2]) -> Frame<'a> {
    Frame {
        size,
        out_origin: [0, 0],
        out_size: size,
        in_origin: [0, 0],
        in_size: [0, 0],
        frame: 0,
        time_q16: 0,
        rate_q16: 24 << 16,
        scale_q16: 1 << 16,
        fuel: 1_000_000,
        input: &[],
        rows: &[],
        values: &[],
    }
}

/// What `source` writes, handed `numbers`: a multiple of a row of them.
fn drawn(source: &str, numbers: &[[f32; 3]]) -> Vec<f32> {
    let kernel = opened(source);
    assert_eq!(kernel.differs(), [], "{source}");
    let size = [ACROSS, numbers.len() as i32 / ACROSS];
    assert_eq!(numbers.len() as i32 % ACROSS, 0, "whole rows");
    let rows: Vec<u32> = (0..3).flat_map(|k| numbers.iter().map(move |of| of[k].to_bits())).collect();
    let frame = Frame { in_size: size, input: &rows[..numbers.len()], rows: &rows, ..drawing(size) };
    let mut output = vec![0; numbers.len()];
    kernel.render(&frame, &mut output).expect("not cut");
    output.into_iter().map(f32::from_bits).collect()
}

/// `count` words no two runs of the tests see otherwise.
fn thrown(count: usize) -> impl Iterator<Item = u32> {
    (0..count as u32).map(|at| {
        let mut word = at.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
        word = (word ^ (word >> 16)).wrapping_mul(0x7feb_352d);
        word = (word ^ (word >> 15)).wrapping_mul(0x846c_a68b);
        word ^ (word >> 16)
    })
}

/// Four rows' and more of three numbers of every size there is, those a
/// device may take its own way first: zeros of both signs, what it flushes,
/// what is past the largest and what is no number.
fn every_size() -> Vec<[f32; 3]> {
    let odd = [
        0.0, -0.0, 1.0, -1.0, 0.5, 1e-45, -1e-45, 1e-38, f32::MIN_POSITIVE, 2.4e-38, 3.0, f32::MAX, f32::MIN, f32::INFINITY,
        f32::NEG_INFINITY, f32::NAN,
    ];
    let mut numbers = Vec::new();
    for a in odd {
        for b in odd {
            numbers.push([a, b, 1.0]);
        }
    }
    let words: Vec<u32> = thrown(3 * 64 * 60).collect();
    numbers.extend(words.chunks_exact(3).map(|word| [word[0], word[1], word[2]].map(f32::from_bits)));
    numbers
}

/// How many floats lie between `a` and `b`.
fn apart(a: f32, b: f32) -> u32 {
    let place = |x: f32| if x.is_sign_negative() { -((x.to_bits() & 0x7fff_ffff) as i64) } else { i64::from(x.to_bits()) };
    (place(a) - place(b)).unsigned_abs() as u32
}

#[test]
fn a_sum_a_product_and_a_quotient_are_the_nearest_float_held() {
    let numbers = every_size();
    let nearest: [(&str, fn(f32, f32) -> f32); 12] = [
        ("a + b", |a, b| a + b),
        ("a - b", |a, b| a - b),
        ("a * b", |a, b| a * b),
        ("a / b", |a, b| if a == 0.0 { 0.0 } else { a / b }),
        // By a number that is written, a product with the nearest to one
        // over it.
        ("a / 49.0", |a, _| a * (1.0 / 49.0)),
        ("a / SEVENS", |a, _| a * (1.0 / 49.0)),
        ("(vec2(1.0, a) / 49.0).y", |a, _| a * (1.0 / 49.0)),
        // One over this is too small to be held.
        ("a / 3e38", |a, _| a / 3e38),
        ("-a", |a, _| -a),
        // Each component of a vector by itself.
        ("(vec2(1.0, a) * vec2(b)).y", |a, b| a * b),
        ("(vec3(1.0, 2.0, a) * vec3(b)).z", |a, b| a * b),
        ("(vec4(1.0, 2.0, 3.0, a) * vec4(b)).w", |a, b| a * b),
    ];
    for (written, nearest) in nearest {
        let source = answering("const SEVENS: f32 = 49.0;", &format!("anicel_out(bitcast<u32>({written}));"));
        for (of, drawn) in numbers.iter().zip(drawn(&source, &numbers)) {
            let (a, b) = (held(of[0]), held(of[1]));
            let right = held(nearest(a, b));
            assert_eq!(drawn.to_bits(), right.to_bits(), "{written} of {a:?} and {b:?}: {drawn:?}, not {right:?}");
        }
    }
}

/// The library's `name` as a function `mended` of a plugin's own, its `guess`
/// `off` by so many of its last places.
fn off_by(name: &str, off: i32) -> String {
    let start = LIBRARY.find(&format!("fn anicel_host_left_{name}(")).expect("the library's");
    let whole = &LIBRARY[start..];
    let whole = &whole[..whole.find("\n}\n").expect("its end") + 2];
    let guess = whole.lines().find(|line| line.contains("let guess = ")).expect("a guess");
    let worse = guess.replace(';', &format!(" + ({off});"));
    whole.replace(&format!("anicel_host_left_{name}"), "mended").replace(guess, &worse)
}

/// 🚨WHATEVER THE DEVICE GUESSED: the guess is each device's own, and what
/// comes of it is not. This machine's is as near as one is, so it is made
/// worse here than any device's.
#[test]
fn a_quotient_and_a_root_come_right_from_a_guess_that_is_off() {
    // The hardest to tell from a tie: what is left over is half of what is
    // divided by and half of one, the nearest there is to a half. That is
    // what a 24-bit number leaves that is 2 to the -24th of an odd one's
    // remainders, where it is the more of the two, or to the -25th.
    let mut hard = Vec::new();
    for by in (0x80_0001u64..0x100_0000).step_by(77_778) {
        let half = by.div_ceil(2);
        let more = (0..23).fold(half, |power, _| power * half % by);
        let less = more * half % by;
        let of = [by + more, 2 * by - more, less, by - less];
        let of = of.into_iter().filter(|of| (0x80_0000..0x100_0000).contains(of));
        hard.extend(of.map(|of| [of as f32, by as f32, 0.0]));
    }
    assert!(hard.len() > 100, "LIVENESS: {}", hard.len());
    let mut numbers = every_size();
    numbers.extend(hard.iter().cycle().take(hard.len().next_multiple_of(64)));
    for off in [-5, 1, 5] {
        let quotient = answering(&off_by("quotient", off), "anicel_out(bitcast<u32>(mended(a, b)));");
        let root = answering(&off_by("root", off), "anicel_out(bitcast<u32>(mended(a)));");
        let (quotients, roots) = (drawn(&quotient, &numbers), drawn(&root, &numbers));
        for ((of, quotient), root) in numbers.iter().zip(quotients).zip(roots) {
            let (a, b) = (held(of[0]), held(of[1]));
            let right = held(if a == 0.0 { 0.0 } else { a / b });
            assert_eq!(quotient.to_bits(), right.to_bits(), "{off} off: {a:?} over {b:?} is {quotient:?}, not {right:?}");
            assert_eq!(root.to_bits(), a.max(0.0).sqrt().to_bits(), "{off} off: the root of {a:?} is {root:?}");
        }
    }
}

#[test]
fn a_root_is_the_nearest_float_and_none_of_what_is_below_zero() {
    let numbers = every_size();
    let source = answering("", "anicel_out(bitcast<u32>(sqrt(a)));");
    for (of, drawn) in numbers.iter().zip(drawn(&source, &numbers)) {
        let a = held(of[0]);
        assert_eq!(drawn.to_bits(), a.max(0.0).sqrt().to_bits(), "the root of {a:?}: {drawn:?}");
    }
}

#[test]
fn a_float_held_is_a_number_of_a_size_every_device_keeps() {
    // 2^-125 and what is past it is as it is; below, a device may flush it.
    for (x, right) in [
        (2.350_988_7e-38, 2.350_988_7e-38),
        (2.350_988_5e-38, 0.0),
        (-0.0, 0.0),
        (-2.0, -2.0),
        (f32::INFINITY, f32::MAX),
        (f32::NEG_INFINITY, f32::MIN),
        (f32::MAX, f32::MAX),
        (f32::from_bits(0x7fc0_0000), f32::MAX),
        (f32::from_bits(0xffc0_0000), f32::MIN),
    ] {
        assert_eq!(held(x).to_bits(), right.to_bits(), "{x:?}");
    }
    // The same of a number the text says, wherever it stands.
    let source = answering(
        "const SMALL = 1e-39;\nvar<private> kept = 1e-39;",
        "var here = vec2(1e-39, a);\nanicel_out(bitcast<u32>(kept) | bitcast<u32>(SMALL) | bitcast<u32>(here.x) | bitcast<u32>(1e-39f));",
    );
    assert_eq!(drawn(&source, &[[1.0; 3]; 64]), [0.0; 64]);
}

/// A builtin, the numbers it is asked of, what it is worth, and how far from
/// it an answer may be: in last places, or by itself where it nears zero.
struct Asked {
    written: &'static str,
    from: [f64; 2],
    to: [f64; 2],
    worth: fn(f64, f64) -> f64,
    places: u32,
    near: f64,
}

#[test]
fn every_builtin_is_near_what_it_is_worth() {
    let asked = |written, from, to, worth, places, near| Asked { written, from, to, worth, places, near };
    let cases = [
        asked("sin(a)", [-1000.0; 2], [1000.0; 2], |a, _| a.sin(), 2, 2e-7),
        asked("cos(a)", [-1000.0; 2], [1000.0; 2], |a, _| a.cos(), 2, 2e-7),
        asked("tan(a)", [-1.5; 2], [1.5; 2], |a, _| a.tan(), 6, 2e-7),
        asked("asin(a)", [-1.0; 2], [1.0; 2], |a, _| a.asin(), 4, 2e-7),
        asked("acos(a)", [-1.0; 2], [1.0; 2], |a, _| a.acos(), 4, 2e-7),
        asked("atan(a)", [-50.0; 2], [50.0; 2], |a, _| a.atan(), 4, 2e-7),
        asked("atan2(a, b)", [-9.0; 2], [9.0; 2], |a, b| a.atan2(b), 5, 4e-7),
        asked("sinh(a)", [-80.0; 2], [80.0; 2], |a, _| a.sinh(), 80, 2e-7),
        asked("cosh(a)", [-80.0; 2], [80.0; 2], |a, _| a.cosh(), 80, 0.0),
        asked("tanh(a)", [-9.0; 2], [9.0; 2], |a, _| a.tanh(), 4, 2e-7),
        asked("asinh(a)", [-4000.0; 2], [4000.0; 2], |a, _| a.asinh(), 4, 2e-7),
        asked("acosh(a)", [1.0; 2], [4000.0; 2], |a, _| a.acosh(), 4, 2e-7),
        asked("atanh(a)", [-0.999; 2], [0.999; 2], |a, _| a.atanh(), 4, 2e-7),
        asked("exp(a)", [-80.0; 2], [80.0; 2], |a, _| a.exp(), 80, 0.0),
        asked("exp2(a)", [-120.0; 2], [120.0; 2], |a, _| a.exp2(), 4, 0.0),
        asked("log(a)", [0.001; 2], [5000.0; 2], |a, _| a.ln(), 4, 2e-7),
        asked("log2(a)", [0.001; 2], [5000.0; 2], |a, _| a.log2(), 4, 2e-7),
        asked("pow(a, b)", [0.01, -4.0], [20.0, 4.0], |a, b| a.powf(b), 24, 0.0),
        asked("inverseSqrt(a)", [0.001; 2], [5000.0; 2], |a, _| 1.0 / a.sqrt(), 1, 0.0),
        asked("fract(a)", [-50.0; 2], [50.0; 2], |a, _| a - a.floor(), 0, 0.0),
        asked("radians(a)", [-720.0; 2], [720.0; 2], |a, _| a.to_radians(), 2, 0.0),
        asked("degrees(a)", [-7.0; 2], [7.0; 2], |a, _| a.to_degrees(), 2, 0.0),
        asked("a / 49.0", [-9000.0; 2], [9000.0; 2], |a, _| a / 49.0, 2, 0.0),
        asked("a % b", [-50.0, 1.0], [50.0, 9.0], |a, b| a % b, 0, 8e-6),
        asked("mix(a, b, 0.25)", [0.0; 2], [9.0; 2], |a, b| a * 0.75 + b * 0.25, 2, 0.0),
        asked("fma(a, b, 3.0)", [0.0; 2], [9.0; 2], |a, b| a * b + 3.0, 1, 0.0),
        asked("smoothstep(2.0, 5.0, a)", [0.0; 2], [9.0; 2], |a, _| {
            let t = ((a - 2.0) / 3.0).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }, 6, 1e-7),
        asked("clamp(a, -1.0, b)", [-9.0, 0.0], [9.0, 9.0], |a, b| a.max(-1.0).min(b), 0, 0.0),
        asked("ldexp(a, i32(b))", [-9.0; 2], [9.0; 2], |a, b| a * b.trunc().exp2(), 0, 0.0),
        asked("sign(a) + step(0.5, a) * 4.0", [-1.0; 2], [1.0; 2], |a, _| a.signum() + if a < 0.5 { 0.0 } else { 4.0 }, 0, 0.0),
        asked("floor(a) + ceil(a) * 64.0", [-9.0; 2], [9.0; 2], |a, _| a.floor() + a.ceil() * 64.0, 0, 0.0),
        asked("trunc(a) + round(a) * 64.0", [-9.0; 2], [9.0; 2], |a, _| a.trunc() + a.round_ties_even() * 64.0, 0, 0.0),
        asked("modf(a).fract + modf(a).whole * 0.5", [-9.0; 2], [9.0; 2], |a, _| a - a.trunc() + a.trunc() * 0.5, 1, 1e-7),
        asked("ldexp(frexp(a).fract, frexp(a).exp)", [-9.0; 2], [9.0; 2], |a, _| a, 0, 0.0),
    ];
    let mut far = Vec::new();
    for Asked { written, from, to, worth, places, near } in cases {
        let numbers: Vec<[f32; 3]> = thrown(2 * 64 * 32)
            .collect::<Vec<_>>()
            .chunks_exact(2)
            .map(|word| {
                let between = |k: usize| (from[k] + (to[k] - from[k]) * f64::from(word[k]) / f64::from(u32::MAX)) as f32;
                [between(0), between(1), 0.0]
            })
            .collect();
        let source = answering("", &format!("anicel_out(bitcast<u32>({written}));"));
        let mut most = (0, [0.0; 3], 0.0);
        for (of, drawn) in numbers.iter().zip(drawn(&source, &numbers)) {
            let right = worth(of[0].into(), of[1].into());
            let off = apart(drawn, right as f32);
            if (f64::from(drawn) - right).abs() > near && off > most.0 {
                most = (off, *of, drawn);
            }
        }
        if most.0 > places {
            far.push(format!("{written}: {} last places from it at {:?}, {}", most.0, most.1, most.2));
        }
    }
    assert_eq!(far, Vec::<String>::new());
}

/// ⚡Within a polynomial nothing overflows and nothing is tiny, so its sums
/// are kept apart and no more: two operations each and not six.
#[test]
fn a_polynomials_sums_are_kept_apart_and_not_held() {
    let source = answering("", "anicel_out(bitcast<u32>(sin(a)));");
    let kernel = opened(&source);
    let wave = kernel.source().split("fn anicel_host_light_wave").nth(1).expect("the sine's").split("\n}").next();
    let calls = |name: &str| wave.map(|body| body.matches(name).count());
    assert_eq!(calls("anicel_host_left_held"), Some(0));
    assert!(calls("anicel_host_left_apart1") > Some(20), "LIVENESS: {wave:?}");
}

#[test]
fn a_whole_number_is_the_nearest_float() {
    let words = [0, 1, 0x00ff_ffff, 0x0100_0001, 0x0100_0003, 0x7fff_ffbf, 0x7fff_ffc0, 0x8000_0000, 0xffff_ff7f, u32::MAX];
    let words: Vec<u32> = words.into_iter().chain(thrown(64 * 20 - 10)).collect();
    let numbers: Vec<[f32; 3]> = words.iter().map(|&word| [f32::from_bits(word); 3]).collect();
    let of = |made: &str| {
        let answer = format!("let here = anicel_here();\n  let word = anicel_row(0, here.x, here.y);\n  anicel_out(bitcast<u32>({made}));");
        drawn(&answering("", &answer), &numbers)
    };
    for ((&word, unsigned), signed) in words.iter().zip(of("f32(word)")).zip(of("f32(bitcast<i32>(word))")) {
        assert_eq!((unsigned, signed), (word as f32, word as i32 as f32), "{word:#010x}");
    }
}

/// 📐IEEE 754's binary16: every one of its bits against what they are worth,
/// and what lies halfway between two of them, a last place to either side
/// of it, and past the largest.
#[test]
fn a_half_float_is_the_nearest_and_read_back_exactly() {
    let worth = |half: u32| {
        let (exponent, part) = ((half >> 10) as i32 & 31, f64::from(half & 1023));
        if exponent == 0 { part * 2f64.powi(-24) } else { (1.0 + part / 1024.0) * 2f64.powi(exponent - 15) }
    };
    let mut numbers = Vec::new();
    let mut right = Vec::new();
    for past in [65519.0, 65520.0, 1e9, f32::INFINITY] {
        numbers.push([past, -past, f32::from_bits(0x7bff)]);
        right.push(0x7bff);
    }
    for half in (0..0x7bff).step_by(3).chain([0x3fe, 0x3ff, 0x400, 0x7bfe]) {
        let (low, high) = (worth(half) as f32, worth(half + 1) as f32);
        let middle = ((f64::from(low) + f64::from(high)) / 2.0) as f32;
        let even = half + (half & 1);
        for (x, bits) in [(low, half), (middle.next_down(), half), (middle, even), (middle.next_up(), half + 1)] {
            numbers.push([x, -x, f32::from_bits(bits)]);
            right.push(bits);
        }
    }
    numbers.truncate(numbers.len() / 64 * 64);
    let packed = drawn(&answering("", "anicel_out(pack2x16float(vec2(a, b)));"), &numbers);
    for ((of, half), drawn) in numbers.iter().zip(&right).zip(packed) {
        // What is held to nothing has lost its sign too.
        let below = if held(of[1]) == 0.0 { 0 } else { half | 0x8000 };
        assert_eq!(drawn.to_bits(), half | (below << 16), "{of:?}: {:#010x}", drawn.to_bits());
    }
    let read = "let here = anicel_here();\n  let two = unpack2x16float(anicel_row(2, here.x, here.y) * 0x10001u);\n  \
                anicel_out(bitcast<u32>(two.x * f32(two.x == two.y)));";
    let read = drawn(&answering("", read), &numbers);
    let quantized = drawn(&answering("", "anicel_out(bitcast<u32>(quantizeToF16(b)));"), &numbers);
    for ((half, read), quantized) in right.iter().zip(read).zip(quantized) {
        assert_eq!(f64::from(read), worth(*half), "{half:#06x}");
        assert_eq!(f64::from(quantized), -worth(*half), "{half:#06x}");
    }
}

#[test]
fn where_a_builtin_has_no_answer_it_has_one_of_the_hosts() {
    let source = |written: &str| answering("", &format!("anicel_out(bitcast<u32>({written}));"));
    for (written, right) in [
        ("sqrt(-1.0 * b)", 0.0),
        ("inverseSqrt(a)", f32::MAX),
        ("log(a)", -3.402_823_5e38 * 0.693_147_2),
        ("log2(-b)", f32::MIN),
        ("pow(a, a)", 1.0),
        ("pow(a, b)", 0.0),
        ("pow(a, -b)", f32::MAX),
        ("pow(-b, b)", 0.0),
        ("asin(b * 2.0)", 1.570_796_4),
        ("acos(b * -2.0)", 3.141_592_7),
        ("acosh(a)", 0.0),
        ("atanh(b)", f32::MAX),
        ("atan2(a, a)", 0.0),
        ("exp(b * 1000.0)", f32::MAX),
        ("exp(b * -1000.0)", 0.0),
        ("normalize(vec2(a, a)).x", 0.0),
        ("a / a", 0.0),
        ("b / a", f32::MAX),
        ("smoothstep(b, b, b)", 0.0),
        // The low past the high: the high.
        ("clamp(a, b, -b)", -1.0),
        ("ldexp(b, i32(b) * 128)", f32::MAX),
        ("ldexp(b, i32(b) * -126)", 0.0),
        ("sign(a)", 0.0),
        // Whole, and nothing: with no sign.
        ("ceil(b * -0.5)", 0.0),
        ("round(b * -0.5)", 0.0),
        // Past the largest whole number, the largest float there is under it.
        ("f32(i32(b * 1e10) & 255)", 128.0),
        ("f32(u32(b * 1e10) & 255u)", 0.0),
        ("frexp(a).fract", 0.0),
        ("f32(frexp(a).exp)", 0.0),
        ("unpack2x16float(0x7c00u).x", f32::MAX),
        ("unpack2x16float(0xfe000000u).y", f32::MIN),
    ] {
        let drawn = drawn(&source(written), &[[0.0, 1.0, 0.0]; 64]);
        assert_eq!(drawn[0].to_bits(), right.to_bits(), "{written}: {:?}, not {right:?}", drawn[0]);
    }
}

/// Of what is made of several numbers: whole ones, so each answer is exact
/// and says which went where.
#[test]
fn vectors_and_matrices_are_put_together_as_wgsl_has_it() {
    let mut wrong = Vec::new();
    for (written, right) in [
        ("dot(vec2(a, b), vec2(3.0, 4.0))", 11.0),
        ("dot(vec3(a, b, c), vec3(3.0, 4.0, 5.0))", 26.0),
        ("dot(vec4(a, b, c, 7.0), vec4(3.0, 4.0, 5.0, 6.0))", 68.0),
        ("length(-b) + length(vec2(3.0, 4.0) * a)", 7.0),
        ("length(vec3(a, b, b))", 3.0),
        ("length(vec4(a, a, a, a))", 2.0),
        ("distance(a, 4.0) + distance(vec2(a, b), vec2(4.0, 6.0))", 8.0),
        ("distance(vec3(a, b, c), vec3(2.0, 4.0, 5.0)) + distance(vec4(a), vec4(b))", 5.0),
        ("cross(vec3(a, b, c), vec3(4.0, 6.0, 9.0)).x", 0.0),
        ("cross(vec3(a, b, c), vec3(4.0, 6.0, 9.0)).y", 3.0),
        ("cross(vec3(a, b, c), vec3(4.0, 6.0, 9.0)).z", -2.0),
        ("normalize(vec2(0.0, c)).y", 1.0),
        ("normalize(vec3(0.0, -c, 0.0)).y", -1.0),
        ("normalize(vec4(b, b, b, -b)).w", -0.5),
        ("reflect(vec2(a, -b), vec2(0.0, 1.0)).y", 2.0),
        ("reflect(vec3(a, -b, c), vec3(0.0, 1.0, 0.0)).z", 3.0),
        ("reflect(vec4(a, -b, c, a), vec4(1.0, 0.0, 0.0, 0.0)).x", -1.0),
        ("faceForward(vec2(a, b), vec2(1.0, 0.0), vec2(1.0, 0.0)).y", -2.0),
        ("faceForward(vec3(a, b, c), vec3(1.0, 0.0, 0.0), vec3(-1.0, 0.0, 0.0)).z", 3.0),
        ("faceForward(vec4(a), vec4(1.0), vec4(-1.0)).w", 1.0),
        ("refract(vec2(0.0, -a), vec2(0.0, a), 1.0).y", -1.0),
        ("refract(vec3(0.0, -a, 0.0), vec3(0.0, a, 0.0), 0.5).y", -1.0),
        ("refract(vec4(a, 0.0, 0.0, 0.0), vec4(0.0, a, 0.0, 0.0), b).x", 0.0),
        // A matrix is its columns: 1 2 | 3 4 | 5 6.
        ("(M * vec3(a, b, c)).x + (M * vec3(a, b, c)).y * 100.0", 2822.0),
        ("(vec2(a, b) * M).x + (vec2(a, b) * M).z * 100.0", 1705.0),
        ("(M * N)[0].y + (M * N)[1].x * 100.0", 7644.0),
        ("(N * M)[2].z + (N * M)[0].x * 100.0", 1579.0),
        ("(M * b)[1].x + (b * M)[2].y * 100.0", 1206.0),
        ("(M + M)[1].y + (M - M * b)[2].x * 100.0", -492.0),
        ("transpose(M)[1].z + transpose(M)[0].y * 100.0", 306.0),
        ("determinant(mat2x2(a, b, c, 4.0))", -2.0),
        ("determinant(mat3x3(b, 0.0, a, 0.0, c, 0.0, a, 0.0, 4.0))", 21.0),
        ("determinant(mat4x4(a, b, c, 4.0, 2.0, 1.0, 5.0, 3.0, 7.0, 2.0, 1.0, 6.0, 3.0, 4.0, 2.0, 5.0))", -138.0),
        ("(vec4(a, b, c, 4.0) % 3.0).w + (vec2(a, b) + c).y * 10.0", 51.0),
        ("(c - vec2(a, b)).x + (vec3(a, b, c) / vec3(a, 4.0, c)).y", 2.5),
        ("fract(vec2(a, 2.5)).y + sqrt(vec4(4.0 * a)).z + mix(vec2(a), vec2(c), 0.5).x", 4.5),
        ("(-vec3(a, b, c)).y + clamp(vec2(9.0, -9.0) * a, vec2(0.0), vec2(5.0)).x", 3.0),
        ("bitcast<f32>(pack4x8unorm(vec4(0.0, 1.0, a * 0.5, 2.0)) ^ 0xff80ff00u)", 0.0),
        ("f32(pack4x8snorm(vec4(-a, 0.0, a, -9.0)) >> 8u)", 8_486_656.0),
        ("f32(pack2x16unorm(vec2(a, 0.5)) >> 16u)", 32768.0),
        ("f32(pack2x16snorm(vec2(0.5, -1.0)) & 0xffffu)", 16384.0),
        ("unpack4x8unorm(0xff00ff33u).x * 5.0 + unpack4x8unorm(0xff00ff33u).w", 2.0),
        ("unpack4x8snorm(0x7f81807fu).y + unpack4x8snorm(0x7f81807fu).z * 4.0", -5.0),
        ("unpack2x16unorm(0xffff0000u).y + unpack2x16unorm(0xffff0000u).x", 1.0),
        ("unpack2x16snorm(0x80007fffu).x + unpack2x16snorm(0x80007fffu).y * 4.0", -3.0),
        ("f32(u32(b * 1.75)) + f32(i32(-b * 1.75)) * 10.0 + f32(a > 0.5) * 100.0", 73.0),
        ("f32(u32(a * 1e10) >> 8u) + f32(i32(a * -1e10) >> 8u)", 8_388_607.0),
        ("f32(4000000001u) - 4e9 + f32(-2147483647) + 2147483648.0", 0.0),
    ] {
        let shapes = "const M = mat3x2(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);\nconst N = mat2x3(1.0, 3.0, 5.0, 7.0, 8.0, 9.0);";
        let source = answering(shapes, &format!("anicel_out(bitcast<u32>({}));", written.replace('M', "MATS.m").replace('N', "MATS.n")))
            .replace(shapes, "struct Mats { m: mat3x2<f32>, n: mat2x3<f32> }\nvar<private> MATS: Mats;")
            .replace(
                "let a = handed(0);",
                "MATS = Mats(mat3x2(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), mat2x3(1.0, 3.0, 5.0, 7.0, 8.0, 9.0)); let a = handed(0);",
            );
        let drawn = drawn(&source, &[[1.0, 2.0, 3.0]; 64]);
        if drawn[0] != right {
            wrong.push(format!("{written}: {:?}, not {right:?}", drawn[0]));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// Everywhere a plugin may keep a float, and each kind of statement one is
/// made under.
#[test]
fn a_float_is_answered_wherever_it_is_kept() {
    let extra = "
struct Drop { at: vec2<f32>, how: array<f32, 3>, whole: i32 }
var<workgroup> shared_row: array<f32, 256>;
var<workgroup> first: f32;
var<workgroup> count: atomic<u32>;
var<private> last: Drop;
const TABLE = array<f32, 4>(0.5, 0.25, 0.125, 1.0);
fn halved(x: ptr<function, f32>) { *x = *x / 2.0; }
fn drop_of(x: f32) -> Drop { return Drop(vec2(x, x + 1.0), array(x, x * 2.0, x * 3.0), i32(x)); }";
    let body = "
  shared_row[i] = a * 2.0;
  atomicAdd(&count, 1u);
  workgroupBarrier();
  let start = workgroupUniformLoad(&first) + 8.0;
  var sum = TABLE[i & 3u] * 0.0;
  for (var k = 0; k < 4; k++) {
    switch (k) {
      case 1: { sum += shared_row[i]; }
      case 2: { sum -= 0.5 * a; continue; }
      default: { sum = sum + 0.25; }
    }
  }
  loop { sum += 1.0; continuing { break if sum > start; } }
  var half = sum;
  halved(&half);
  last = drop_of(half);
  var parts = modf(last.how[1]);
  let kept = parts.fract;
  var halves = frexp(vec2(last.how[1], 0.75));
  if (halves.exp.x != 4 || ldexp(halves.fract, halves.exp).y != 0.75) { sum = 1e9; }
  let two = array<vec2<f32>, 2>(last.at, last.at.yx);
  last.how[u32(a) % 3u] += kept;
  anicel_out(bitcast<u32>(select(two[1].x, two[0].x, half < 0.0) + last.how[1] + f32(last.whole) + f32(atomicLoad(&count))));";
    // a = 1: 0.25 + 2 - 0.5 + 0.25 = 2, to 9 a one at a time; half of it is
    // 4.5, twice which has no part; 5.5 + 9 + 4 + 256.
    let source = answering(extra, body);
    assert_eq!(drawn(&source.replace("a / 2.0", "a * 0.5"), &[[1.0, 0.0, 0.0]; 256]), [274.5; 256]);
    // What the device is given is the plugin's drawing alone, still cut.
    let kernel = opened(&source);
    let given = kernel.source();
    assert!(given.contains("anicel_host_spend") && !given.contains("anicel_reach"), "{given}");
    let uncut = open_uncut(&source).unwrap_or_else(|refusal| panic!("{refusal}"));
    assert!(!uncut.source().contains("anicel_host_spend(") && uncut.source().contains("anicel_host_left_held1"));
}

#[test]
fn a_plugin_that_asks_for_no_answer_is_given_none() {
    let kernel = opened(crate::sources::INVERT.wgsl);
    let source = kernel.source();
    assert!(["left_", "light_", "same_", "whole_"].iter().all(|begins| !source.contains(&format!("anicel_host_{begins}"))));
}

#[test]
fn a_float_answered_by_the_host_costs_what_answers_it() {
    let turn = |body: &str| {
        opened(&answering("", &format!("var x = a; for (var k = 0u; k < 9u; k++) {{ {body} }} anicel_out(bitcast<u32>(x));"))).loops()[0]
            .turn
    };
    let plain = turn("x = x + b;");
    assert_eq!(turn("x = x * b;"), plain, "a product is one, as a sum is");
    let quotient = turn("x = x / b;") - plain;
    assert!((60..200).contains(&quotient), "{quotient}");
    assert_eq!(turn("x = (vec2(x) / b).x;") - turn("x = (vec2(x) + b).x;"), 2 * quotient, "a component at a time");
    let power = turn("x = pow(x, b);") - plain;
    assert!((100..400).contains(&power), "{power}");
    // A matrix's product is a product and a sum for each of its numbers.
    let put = "var m = mat3x2(x, b, c, x, b, c);";
    let product = turn(&format!("{put} x = (m * vec3(b)).x;")) - turn(&format!("{put} x = (m[0] * vec2(b)).x;"));
    assert!((10..14).contains(&product), "{product}");
    // A word a `switch` may choose by, one.
    let ways = |more: &str| turn(&format!("switch k {{ case 1u: {{ x = x + b; }} {more} default: {{ }} }}"));
    assert_eq!(ways("case 2u, 5u: { x = x + b; } case 9u: { }"), ways("") + plain - turn("") + 3);
}

/// What the CPU cannot tell: it makes the nearest float of any whole number,
/// and a clamp whose low is past its high one way. A device may not.
#[test]
fn what_a_device_may_answer_its_own_way_is_not_left_to_it() {
    let given = |made: &str| {
        let answer = format!("let here = anicel_here();\n  let word = anicel_row(0, here.x, here.y);\n  anicel_out(bitcast<u32>({made}));");
        let kernel = opened(&answering("", &answer));
        kernel.source().split("fn anicel_render(").nth(1).expect("the render").to_string()
    };
    for (made, answered) in [
        ("f32(word)", true),
        ("f32(word >> 8u)", false),
        ("f32(word >> 7u)", true),
        ("f32(word & 0xffffffu)", false),
        ("f32(word & 0x1ffffffu)", true),
        ("f32(vec2<u32>(word & 255u, word).y)", true),
        ("f32(unpack4xU8(word).x)", false),
        ("f32(unpack4xU8(word).zyx.y)", false),
        ("f32(vec2<u32>(word).y)", true),
    ] {
        assert_eq!(given(made).contains("anicel_host_same_from_u32"), answered, "{made}");
    }
    assert!(given("f32(bitcast<i32>(word))").contains("anicel_host_same_from_i32"));
    assert!(given("sin(0.5)").contains("anicel_host_left_none"), "numbers alone");
    assert!(!given("sin(a)").contains("anicel_host_left_none"), "worked out as it is run, as it is written");
    let between = given("clamp(a, b, c)");
    assert!(!between.contains("clamp(") && between.contains("min(") && between.contains("max("), "{between}");
}

#[test]
fn numbers_a_builtin_alone_is_worked_out_of_are_put_off_or_told_of() {
    // naga folds them by the machine's maths as it parses.
    let line = |source: &str| -> Vec<u32> { opened(source).differs().iter().map(|differs| differs.line).collect() };
    for (extra, body, lines) in [
        ("const TURN = sin(0.5);", "anicel_out(u32(TURN * a));", vec![1]),
        ("", "let x = pow(2.0, 0.3);\nanicel_out(u32(x * a));", vec![]),
        ("", "const x = pow(2.0, 0.3);\nanicel_out(u32(x * a * sin(cos(0.5) - 1.0)));", vec![6]),
        ("var<private> x: f32 = exp(1.0);", "x += log (2.0); anicel_out(u32(x));", vec![1]),
        ("", "let x = pow(2.0, a);\nanicel_out(u32(x * sqrt(3.0) * radians(30.0)));", vec![]),
        ("fn sin1(x: f32) -> f32 { return sin(x); }", "anicel_out(u32(sin1(0.5)));", vec![]),
    ] {
        let source = answering(extra, body);
        let at = source.lines().position(|line| line.contains("let a = handed")).expect("the line") as u32 + 1;
        let lines: Vec<u32> = lines.iter().map(|&line| if line == 6 { at + 1 } else { line }).collect();
        assert_eq!(line(&source), lines, "{source}");
    }
    // What is put off is what the same of numbers handed as it runs comes to.
    let numbers = [[2.0, 0.3, -1.0]; 64];
    let drawn = |written: &str| drawn(&answering("", &format!("anicel_out(bitcast<u32>({written}));")), &numbers)[0];
    for (known, handed) in [
        ("pow(2.0, 0.3)", "pow(a, b)"),
        ("sin(cos(0.3) - 1.0)", "sin(cos(b) + c)"),
        ("atan2(-1.0, 0.3)", "atan2(c, b)"),
        ("log(vec2(2.0, 0.3)).y", "log(b)"),
        ("tanh(/* ) */ 0.3 * 2.0)", "tanh(b * a)"),
    ] {
        assert_eq!(drawn(known).to_bits(), drawn(handed).to_bits(), "{known}");
    }
}

/// What a plugin whose ways are chosen by its group's shared memory writes:
/// `ways` over the word `k`, eight turns of it, into `r`.
fn chosen(ways: &str) -> String {
    format!(
        "var<workgroup> words: array<u32, 256>;
fn way(k: u32) -> u32 {{
  switch k {{
    case 0u: {{ return 1u; }}
    case 1u: {{ if (k == 1u) {{ return 2u; }} else {{ return 5u; }} }}
    case 2u, 3u: {{ switch k {{ case 2u: {{ return 30u; }} default: {{ return 31u; }} }} }}
    default: {{ return 9u; }}
  }}
}}
fn partway(k: u32, r: u32) -> u32 {{
  var on = r;
  switch k {{
    case 3u: {{ switch r % 5u {{ case 1u: {{ if (r > 50u) {{ break; }} return 7u; }} default: {{ return r + 3u; }} }} }}
    default: {{ on += 9u; }}
  }}
  return on;
}}
fn halfway(k: u32, r: u32) -> u32 {{
  var on = r;
  switch k {{ case 1u: {{ on += 9u; if (r > 50u) {{ return 7u; }} else {{ on += 1u; }} }} default: {{ on += 9u; }} }}
  return on;
}}
fn anicel_reach() -> u32 {{ return 0u; }}
@compute @workgroup_size(16, 16)
fn anicel_render(@builtin(global_invocation_id) at: vec3<u32>, @builtin(local_invocation_index) i: u32) {{
  words[i] = i % 8u;
  workgroupBarrier();
  var r = i;
  for (var o = 0u; o < 8u; o++) {{
    let k = words[(i + o) % 256u];
    {ways}
    r = r * 3u + k;
  }}
  anicel_out(r);
}}
"
    )
}

/// WGSL has no name for what a swap that compares gives, nor for the two of
/// `modf` and `frexp`: kept in a variable, each is written under the host's.
/// [`opened`] reads what the device is given.
#[test]
fn what_wgsl_has_no_name_for_is_given_one() {
    let source = "var<workgroup> count: atomic<u32>;
fn anicel_reach() -> u32 { return 0u; }
@compute @workgroup_size(8, 8)
fn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {
  var parts = modf(vec2(1.25, f32(at.x)));
  var halves = frexp(f32(at.y));
  var swapped = atomicCompareExchangeWeak(&count, 0u, 1u);
  if (at.x == 3u) { parts = modf(vec2(0.5)); halves = frexp(9.0); swapped = atomicCompareExchangeWeak(&count, 1u, 2u); }
  anicel_out(select(swapped.old_value, u32(parts.whole.y) + u32(halves.exp), swapped.exchanged));
}
";
    assert!(opened(source).source().contains("atomicCompareExchangeWeak"));
}

/// 🚨Intel's driver takes a `switch` over a word of shared memory wrongly:
/// one is given to no device, and the `if`s it is taken apart into go where
/// it went.
#[test]
fn a_switch_over_a_groups_memory_is_taken_apart_and_goes_the_same_ways() {
    /// A way of `k`'s: what becomes of `r` — an error where the turn goes on
    /// to the next at once with it.
    type Way = fn(u32, u32) -> Result<u32, u32>;
    let cases: [(&str, Way); 12] = [
        ("switch k { case 0u: { r += 1u; } case 5u: { r ^= 9u; } default: { r += 100u; } }", |k, r| {
            Ok(match k { 0 => r.wrapping_add(1), 5 => r ^ 9, _ => r.wrapping_add(100) })
        }),
        ("switch k { default: { r += 100u; } case 1u, 2u, 3u: { r ^= 9u; break; } }", |k, r| {
            Ok(if (1..4).contains(&k) { r ^ 9 } else { r.wrapping_add(100) })
        }),
        ("switch i32(k) - 3 { case -3: { r += 1u; } case 4, default: { r += 7u; } case 0: { } }", |k, r| {
            Ok(r.wrapping_add(match k { 0 => 1, 3 => 0, _ => 7 }))
        }),
        ("switch k { default: { r += 5u; } }", |_, r| Ok(r.wrapping_add(5))),
        // Left before its end, on some ways of the word it chose by.
        ("switch k { case 2u: { if (r > 40u) { break; } r += 1u; } default: { r ^= 3u; } }", |k, r| {
            Ok(if k != 2 { r ^ 3 } else if r > 40 { r } else { r + 1 })
        }),
        // And the turn it is in left from there, from one in another too.
        (
            "switch k { case 2u: { if (r > 40u) { break; } r += 1u; continue; }
               case 3u: { switch r % 3u { case 0u: { if (r > 9u) { continue; } r += 2u; } default: { break; } } r += 4u; }
               case 4u: {
                 switch r % 5u {
                   case 1u: { if (r > 90u) { break; } if (r > 30u) { continue; } r += 1u; }
                   default: { r += 2u; }
                 }
                 if (r % 2u == 0u) { continue; }
                 r += 6u;
               }
               default: { for (var n = 0u; n < 9u; n++) { if (n == 2u) { continue; } if (n > k) { break; } r += n; } } }",
            |k, r| match k {
                2 if r > 40 => Ok(r),
                2 => Err(r + 1),
                3 if r % 3 == 0 && r > 9 => Err(r),
                3 if r % 3 == 0 => Ok(r + 6),
                3 => Ok(r.wrapping_add(4)),
                4 if r % 5 == 1 && r <= 90 && r > 30 => Err(r),
                4 => {
                    let on = if r % 5 != 1 { r.wrapping_add(2) } else { r + u32::from(r <= 90) };
                    if on % 2 == 0 { Err(on) } else { Ok(on.wrapping_add(6)) }
                }
                _ => Ok(r.wrapping_add((0..=k.min(8)).filter(|n| *n != 2).sum())),
            },
        ),
        // Left for the next turn from one in another alone.
        (
            "switch k {
               case 4u: { if (r > 90u) { break; } switch r % 5u { case 1u: { continue; } default: { r += 2u; } } r += 1u; }
               default: { }
             }",
            |k, r| if k != 4 || r > 90 { Ok(r) } else if r % 5 == 1 { Err(r) } else { Ok(r + 3) },
        ),
        // One side of a way's end goes on, and the other does not.
        ("switch k { case 1u: { if (r > 50u) { continue; } else { r += 1u; } } default: { r += 9u; } }", |k, r| {
            if k != 1 { Ok(r.wrapping_add(9)) } else if r > 50 { Err(r) } else { Ok(r + 1) }
        }),
        // Every way of one in a way returns but the one that leaves it.
        ("r = partway(k, r);", |k, r| {
            Ok(if k != 3 { r.wrapping_add(9) } else if r % 5 != 1 { r.wrapping_add(3) } else if r > 50 { r } else { 7 })
        }),
        ("r = halfway(k, r);", |k, r| Ok(if k != 1 { r.wrapping_add(9) } else if r > 50 { 7 } else { r + 10 })),
        ("switch k { case 6u: { anicel_out(7u); return; } default: { r += 1u; } }", |_, r| Ok(r.wrapping_add(1))),
        // Every way of a function's own returns, one of another `switch`'s.
        ("r += way(k);", |k, r| Ok(r.wrapping_add([1, 2, 30, 31, 9, 9, 9, 9][k as usize]))),
    ];
    for (ways, way) in cases {
        let source = chosen(ways);
        let kernel = opened(&source);
        assert!(!kernel.source().contains("switch"), "{ways}:\n{}", kernel.source());
        let returns = ways.contains("return");
        let mut output = vec![0; 256];
        kernel.render(&drawing([16, 16]), &mut output).expect("not cut");
        for (i, drawn) in (0u32..256).zip(output) {
            let mut r = i;
            for o in 0..8 {
                let k = (i + o) % 256 % 8;
                r = way(k, r).map_or_else(|on| on, |r| r.wrapping_mul(3).wrapping_add(k));
            }
            assert_eq!(drawn, if returns { 7 } else { r }, "{ways} at {i}");
        }
    }
}

/// Pairs of whole numbers of every size, those that stand at an edge first:
/// nothing, one, the largest, the least and what is a last place from a
/// multiple.
fn every_pair() -> Vec<[u32; 2]> {
    let edges = [0, 1, 2, 3, 7, 255, 0xffff, 1 << 24, (1 << 24) + 1, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 1, u32::MAX];
    let edges = edges.into_iter().flat_map(|a| edges.map(|b| [a, b]));
    let words: Vec<u32> = thrown(3 * 2000).collect();
    let any = words.chunks_exact(3).enumerate().flat_map(|(at, of)| {
        let by = of[1] >> [0, 8, 16, 24][at % 4];
        // A multiple as large as there is, and the last before it.
        let whole = by.wrapping_mul(u32::MAX.checked_div(by).unwrap_or(0));
        [[of[0] >> (at % 29), by], [whole, by], [whole.wrapping_sub(1), by]]
    });
    let mut pairs: Vec<_> = edges.chain(any).collect();
    pairs.truncate(pairs.len() / ACROSS as usize * ACROSS as usize);
    pairs
}

/// `made`, of the words `p` and `q` and of `s` and `t`, the same signed.
fn divided(made: &str, pairs: &[[u32; 2]]) -> Vec<u32> {
    drawn_of(&divides(made), pairs)
}

fn divides(made: &str) -> String {
    let words = "let here = anicel_here(); let p = anicel_row(0, here.x, here.y); let q = anicel_row(1, here.x, here.y);";
    format!(
        "@compute @workgroup_size(16, 16)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {{\n  \
         {words} let s = bitcast<i32>(p); let t = bitcast<i32>(q);\n  {made}\n}}\n\
         fn anicel_reach() -> u32 {{ return 0u; }}\n"
    )
}

/// 🚨A device may divide whole numbers wrongly (whole.wgsl), so none is left
/// to: a quotient and a remainder are WGSL's, however they are written.
#[test]
fn whole_numbers_divide_right_with_no_division_of_the_devices() {
    let pairs = every_pair();
    let by = |b: u32| b.max(1);
    let by_signed = |b: u32| if b == 0 { 1 } else { b as i32 };
    let over = move |a: u32, b: u32| a / by(b);
    let rest = move |a: u32, b: u32| a % by(b);
    let over_signed = move |a: u32, b: u32| (a as i32).wrapping_div(by_signed(b)) as u32;
    let rest_signed = move |a: u32, b: u32| (a as i32).wrapping_rem(by_signed(b)) as u32;
    let cases: [(&str, &dyn Fn(u32, u32) -> u32); 11] = [
        ("anicel_out(p / q);", &over),
        ("anicel_out(p % q);", &rest),
        ("anicel_out(bitcast<u32>(s / t));", &over_signed),
        ("anicel_out(bitcast<u32>(s % t));", &rest_signed),
        ("anicel_out(p / 3u);", &|a, _| a / 3),
        ("anicel_out(p % 200001u);", &|a, _| a % 200_001),
        ("anicel_out(bitcast<u32>(s / -7));", &|a, _| (a as i32 / -7) as u32),
        ("anicel_out(bitcast<u32>(s % 4));", &|a, _| (a as i32 % 4) as u32),
        ("let v = vec3<u32>(p, q, 9u) / q; anicel_out(v.x ^ v.z);", &|a, b| over(a, b) ^ over(9, b)),
        ("var v = vec2<i32>(s, t); v %= vec2<i32>(t, 5); anicel_out(bitcast<u32>(v.x ^ v.y));", &|a, b| {
            rest_signed(a, b) ^ rest_signed(b, 5)
        }),
        ("var on = p; on /= q; anicel_out(on);", &over),
    ];
    for (made, right) in cases {
        let kernel = opened(&divides(made));
        let render = kernel.source().split("fn anicel_render(").nth(1).expect("the render");
        assert!(!render.contains(" / ") && !render.contains(" % "), "{render}");
        assert!(!kernel.source().contains("anicel_host_left_held1"), "the floats' answers stay out of one with none");
        assert!(!kernel.holds_floats() && kernel.needs() == crate::Anicel::FIRST, "{made}: one of whole numbers still");
        for (&[a, b], drawn) in pairs.iter().zip(divided(made, &pairs)) {
            assert_eq!(drawn, right(a, b), "{made} of {a} and {b}");
        }
    }
}

/// The answer stands on no device's quotient: a guess four last places to
/// either side is put right all the same.
#[test]
fn a_whole_quotient_comes_right_from_a_guess_that_is_off() {
    let pairs = every_pair();
    for off in ["0.9999995", "1.0000005"] {
        let library = crate::same::WHOLES.replace("0.999998 / f32(by)", &format!("0.999998 / f32(by) * {off}"));
        assert_ne!(library, crate::same::WHOLES, "LIVENESS — the guess stands elsewhere now");
        let written = divides("let parts = anicel_host_left_parts(p, q); anicel_out(parts.x * 31u ^ parts.y);");
        // Its own zero, as the copy's floats are held by the floats' answers
        // as it is opened.
        let own = |text: &str| text.replace("anicel_host_frame.spare", "0u").replace("anicel_host_", "own_");
        let written = own(&library) + &own(&written);
        for (&[a, b], drawn) in pairs.iter().zip(drawn_of(&written, &pairs)) {
            let by = b.max(1);
            assert_eq!(drawn, (a / by).wrapping_mul(31) ^ (a % by), "{a} and {b}, {off}");
        }
    }
}

fn drawn_of(source: &str, pairs: &[[u32; 2]]) -> Vec<u32> {
    let numbers: Vec<_> = pairs.iter().map(|pair| [f32::from_bits(pair[0]), f32::from_bits(pair[1]), 0.0]).collect();
    drawn(source, &numbers).into_iter().map(f32::to_bits).collect()
}

/// What the render of the plugin that writes `made` ([`divides`]) is given.
fn render_of(made: &str) -> String {
    let source = format!("const SIXTY_FOUR = 64u;\nconst BY = vec2<u32>(24u, 8u);\n{}", divides(&format!("anicel_out({made});")));
    opened(&source).source().split("fn anicel_render(").nth(1).expect("the render").to_string()
}

#[test]
fn a_shift_or_a_mask_by_another_name_is_left_as_it_is_written() {
    for made in [
        "p / 64u",
        "p % 64u",
        "(vec2<u32>(p) / 64u).y",
        "p / SIXTY_FOUR",
        "p * 64u",
        "SIXTY_FOUR * p",
        "(vec2(p, q) * vec2(2u, 0u)).x",
        "bitcast<u32>(s * -2147483648)",
        "dot(vec2(p, q), vec2(1u, 256u))",
    ] {
        let render = render_of(made);
        assert!(!render.contains("anicel_host_whole_") && !render.contains('^'), "{made}: {render}");
    }
}

/// 🚨A device may have a product wrong whose one side its compiler knows
/// (whole.wgsl): it is given none — the side the text says the sooner, for
/// that costs nothing —, nor a `countLeadingZeros` that may be of nothing.
#[test]
fn a_product_of_whole_numbers_has_a_side_no_compiler_knows() {
    for (made, hidden) in [
        ("((p & 255u) * 24u) >> 8u", "(24u ^ "),
        ("(24u * (p & 255u)) >> 8u", "(24u ^ "),
        ("bitcast<u32>(s * -3)", "(-3i ^ "),
        ("(vec2(p, q) * BY).x", "(BY ^ vec2("),
        ("(vec2(p, q) * 3u).x", "3u"),
        ("dot(vec2(3u, 5u), vec2(p, q))", "(vec2<u32>(3u, 5u) ^ vec2("),
    ] {
        let render = render_of(made);
        assert!(render.contains(hidden) && render.contains('^'), "{made}: {render}");
    }
    let pairs = every_pair();
    let cases: [(&str, &dyn Fn(u32, u32) -> u32); 12] = [
        ("((p & 255u) * 24u) >> 8u", &|a, _| (a & 255) * 24 >> 8),
        ("p * q", &|a, b| a.wrapping_mul(b)),
        ("p * p", &|a, _| a.wrapping_mul(a)),
        ("bitcast<u32>(s * -3)", &|a, _| a.wrapping_mul(-3i32 as u32)),
        ("(vec2(p, q) * BY).x", &|a, _| a.wrapping_mul(24)),
        ("(q * vec3(p, 1u, 2u)).x", &|a, b| a.wrapping_mul(b)),
        // Shifted down: the product is, and not the number (whole.wgsl).
        ("(p * 5u) >> 1u", &|a, _| a.wrapping_mul(5) >> 1),
        ("bitcast<u32>((s * -9) >> 1u)", &|a, _| ((a as i32).wrapping_mul(-9) >> 1) as u32),
        ("((p * 3u * q) >> 1u) >> (p & 1u)", &|a, b| (a.wrapping_mul(3).wrapping_mul(b) >> 1) >> (a & 1)),
        ("dot(vec3(54u, 183u, 19u), vec3(p, q, 1u)) >> 8u", &|a, b| {
            a.wrapping_mul(54).wrapping_add(b.wrapping_mul(183)).wrapping_add(19) >> 8
        }),
        ("countLeadingZeros(p) * 33u + countLeadingZeros(p & 1u)", &|a, _| {
            a.leading_zeros() * 33 + (a & 1).leading_zeros()
        }),
        ("bitcast<u32>(countLeadingZeros(vec2(s, t)).y)", &|_, b| b.leading_zeros()),
    ];
    for (made, right) in cases {
        let source = format!("const BY = vec2<u32>(24u, 8u);\n{}", divides(&format!("anicel_out({made});")));
        let given = opened(&source).source().to_string();
        assert!(given.lines().filter(|line| line.contains("countLeadingZeros(")).all(|line| line.contains("| 1")), "{given}");
        for (&[a, b], drawn) in pairs.iter().zip(drawn_of(&source, &pairs)) {
            assert_eq!(drawn, right(a, b), "{made} of {a} and {b}");
        }
    }
}

/// What a function is handed a pointer to is a variable of its caller's own,
/// whole and once, whatever the plugin hands it: a part, the invocation's or
/// one twice goes in and comes back by a copy. [`opened`] writes each for
/// Vulkan, where naga panics at a pointer into a part.
#[test]
fn a_function_is_handed_a_whole_variable_of_its_callers_own() {
    let extra = "
struct Pair { at: u32, row: array<u32, 3> }
var<private> last: Pair;
var<private> sum: u32;
fn grown(x: ptr<function, u32>) -> u32 { let was = *x; *x += 3u; return was; }
fn grown_last(x: ptr<private, u32>) { *x += 5u; }
fn on(x: ptr<function, u32>) { _ = grown(x); }
fn both(x: ptr<function, u32>, y: ptr<function, u32>) { *x += 1u; *y += 10u; }
fn turned(p: ptr<function, Pair>, k: u32) { on(&(*p).row[k % 3u]); both(&(*p).row[0], &(*p).row[2]); (*p).at ^= k; }
";
    let pairs = every_pair();
    let cases: [(&str, bool, &dyn Fn(u32, u32) -> u32); 7] = [
        ("var own = p; let was = grown(&own); anicel_out(own ^ was);", false, &|a, _| a.wrapping_add(3) ^ a),
        ("var row = array(p, q, 7u); _ = grown(&row[q % 3u]); anicel_out(row[0] ^ row[1] ^ row[2]);", true, &|a, b| {
            let mut row = [a, b, 7];
            row[(b % 3) as usize] = row[(b % 3) as usize].wrapping_add(3);
            row[0] ^ row[1] ^ row[2]
        }),
        ("last.row[1] = p; grown_last(&last.row[1]); anicel_out(last.row[1] + last.at);", true, &|a, _| a.wrapping_add(5)),
        ("sum = p; grown_last(&sum); grown_last(&sum); anicel_out(sum);", true, &|a, _| a.wrapping_add(10)),
        ("var pair = Pair(p, array(1u, 2u, q)); turned(&pair, p); anicel_out(pair.at + pair.row[p % 3u]);", false, &|a, b| {
            let mut row = [1, 2, b];
            row[(a % 3) as usize] = row[(a % 3) as usize].wrapping_add(3);
            row[(a % 3) as usize].wrapping_add([1, 0, 10][(a % 3) as usize])
        }),
        // The second is what comes back last.
        ("var own = p; both(&own, &own); anicel_out(own);", true, &|a, _| a.wrapping_add(10)),
        ("var a = p; var b = q; both(&a, &b); anicel_out(a ^ b);", false, &|a, b| a.wrapping_add(1) ^ b.wrapping_add(10)),
    ];
    for (made, copies, right) in cases {
        let source = extra.to_string() + &divides(made);
        let given = opened(&source).source().to_string();
        assert!(!given.contains("ptr<private"), "{given}");
        // A copy is a variable more than the plugin's own.
        let render = given.split("fn anicel_render(").nth(1).expect("the render");
        assert_eq!(render.matches("    var ").count() > made.matches("var ").count(), copies, "{made}: {render}");
        for (&[a, b], drawn) in pairs.iter().zip(drawn_of(&source, &pairs)) {
            assert_eq!(drawn, right(a, b), "{made} of {a} and {b}");
        }
    }
}
