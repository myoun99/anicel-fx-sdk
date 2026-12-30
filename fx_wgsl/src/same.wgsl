// ── Floats, alike on every device ────────────────────────────────────────
// Appended after the prelude where a plugin holds a float (same.rs), which
// puts each operation on floats — the plugin's, the prelude's and these
// functions' own — through one that answers alike everywhere:
//
// * `anicel_host_left_…` is left as it is written: integers, and guesses
//   of the device's that are put right in integers.
// * `anicel_host_light_…` has each sum and product kept apart and no more:
//   its numbers are of a size where nothing overflows, and what a device
//   may flush shows in none of them.
// * `anicel_host_same_…` is held whole, as the plugin's own code is.
//
// A float held is never below 2^-125 nor past the largest there is, and its
// zero has no sign: what a device flushes, saturates or signs its own way is
// not there to be told apart.

// A zero no compiler knows, naga neither: what a builtin of numbers alone is
// worked out with as the plugin is run and not before (same.rs's `put_off`).
fn anicel_host_left_none() -> f32 {
  return bitcast<f32>(anicel_host_frame.spare);
}

// What came of one operation, held — and, by the host's zero that no
// compiler knows, nothing fused with it or moved past it.
fn anicel_host_left_held1(x: f32) -> f32 {
  let bits = bitcast<u32>(x) ^ anicel_host_frame.spare;
  let size = bits & 0x7fffffffu;
  let kept = select(bits, 0u, size < 0x01000000u);
  return bitcast<f32>(select(kept, (bits & 0x80000000u) | 0x7f7fffffu, size >= 0x7f800000u));
}

fn anicel_host_left_held2(x: vec2<f32>) -> vec2<f32> {
  let bits = bitcast<vec2<u32>>(x) ^ vec2<u32>(anicel_host_frame.spare);
  let size = bits & vec2<u32>(0x7fffffffu);
  let kept = select(bits, vec2<u32>(0u), size < vec2<u32>(0x01000000u));
  let most = (bits & vec2<u32>(0x80000000u)) | vec2<u32>(0x7f7fffffu);
  return bitcast<vec2<f32>>(select(kept, most, size >= vec2<u32>(0x7f800000u)));
}

fn anicel_host_left_held3(x: vec3<f32>) -> vec3<f32> {
  let bits = bitcast<vec3<u32>>(x) ^ vec3<u32>(anicel_host_frame.spare);
  let size = bits & vec3<u32>(0x7fffffffu);
  let kept = select(bits, vec3<u32>(0u), size < vec3<u32>(0x01000000u));
  let most = (bits & vec3<u32>(0x80000000u)) | vec3<u32>(0x7f7fffffu);
  return bitcast<vec3<f32>>(select(kept, most, size >= vec3<u32>(0x7f800000u)));
}

fn anicel_host_left_held4(x: vec4<f32>) -> vec4<f32> {
  let bits = bitcast<vec4<u32>>(x) ^ vec4<u32>(anicel_host_frame.spare);
  let size = bits & vec4<u32>(0x7fffffffu);
  let kept = select(bits, vec4<u32>(0u), size < vec4<u32>(0x01000000u));
  let most = (bits & vec4<u32>(0x80000000u)) | vec4<u32>(0x7f7fffffu);
  return bitcast<vec4<f32>>(select(kept, most, size >= vec4<u32>(0x7f800000u)));
}

// The same with nothing held: kept apart alone.
fn anicel_host_left_apart1(x: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(x) ^ anicel_host_frame.spare);
}

fn anicel_host_left_apart2(x: vec2<f32>) -> vec2<f32> {
  return bitcast<vec2<f32>>(bitcast<vec2<u32>>(x) ^ vec2<u32>(anicel_host_frame.spare));
}

fn anicel_host_left_apart3(x: vec3<f32>) -> vec3<f32> {
  return bitcast<vec3<f32>>(bitcast<vec3<u32>>(x) ^ vec3<u32>(anicel_host_frame.spare));
}

fn anicel_host_left_apart4(x: vec4<f32>) -> vec4<f32> {
  return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) ^ vec4<u32>(anicel_host_frame.spare));
}

fn anicel_host_left_negated(a: f32) -> f32 {
  let x = bitcast<u32>(a);
  return bitcast<f32>(select(x ^ 0x80000000u, 0u, x == 0u));
}

// The nearest float to `a` over `b`: the device's own quotient, a few of
// its last places out, put right by what is left over, in integers —
// whatever the device guessed. Anything over zero is the largest, and zero
// over anything is zero.
fn anicel_host_left_quotient(a: f32, b: f32) -> f32 {
  let x = bitcast<u32>(a);
  let y = bitcast<u32>(b);
  let sign = (x ^ y) & 0x80000000u;
  let ma = (x & 0x7fffffu) | 0x800000u;
  let mb = (y & 0x7fffffu) | 0x800000u;
  // So that the quotient is of 24 bits, whichever is the more.
  let less = select(0u, 1u, ma < mb);
  let guess = i32(f32(ma) / f32(mb) * f32(0x800000u << less));
  let over = bitcast<i32>((ma << (23u + less)) - bitcast<u32>(guess) * mb);
  let more = i32(round(f32(over) / f32(mb)));
  // Never half a one over: no quotient of two such is a tie.
  let left = 2 * (over - more * i32(mb));
  let q = guess + more + select(0, 1, left > i32(mb)) - select(0, 1, left < -i32(mb));
  let e = i32((x >> 23u) & 255u) - i32((y >> 23u) & 255u) + 126 - i32(less);
  let bits = (clamp(e, -250, 253) << 23u) + q;
  let none = (x & 0x7fffffffu) == 0u;
  let past = e > 253 || bits >= 0x7f800000 || (y & 0x7fffffffu) == 0u;
  let kept = select(sign | bitcast<u32>(bits), 0u, bits < 0x01000000);
  return bitcast<f32>(select(select(kept, sign | 0x7f7fffffu, past), 0u, none));
}

// The nearest float to the root of `a`, as the quotient is; zero of what is
// below it.
fn anicel_host_left_root(a: f32) -> f32 {
  let x = bitcast<u32>(a);
  if (x == 0u || (x >> 31u) == 1u) {
    return 0.0;
  }
  let even = 1u - ((x >> 23u) & 1u);
  let m = ((x & 0x7fffffu) | 0x800000u) << even;
  let e = i32(x >> 23u) - i32(even);
  let guess = i32(sqrt(f32(m)) * 2896.3093);
  let over = bitcast<i32>((m << 23u) - bitcast<u32>(guess) * bitcast<u32>(guess));
  let more = i32(floor(f32(over) / f32(2 * guess)));
  var s = guess + more;
  var left = over - more * (2 * guess + more);
  if (left < 0) {
    s = s - 1;
    left = left + 2 * s + 1;
  }
  if (left > 2 * s) {
    left = left - (2 * s + 1);
    s = s + 1;
  }
  let up = select(0, 1, left > s);
  return bitcast<f32>(((((e - 173) >> 1u) + 150) << 23u) + s - 0x800000 + up);
}

// Of 24 bits at the most, so a float as it is.
fn anicel_host_left_few(v: u32) -> f32 {
  return f32(v);
}

// `x` times 2^`k`.
fn anicel_host_left_scaled(x: f32, k: i32) -> f32 {
  let bits = bitcast<u32>(x);
  let at = i32((bits >> 23u) & 255u) + clamp(k, -600, 600);
  if ((bits & 0x7fffffffu) == 0u || at < 2) {
    return 0.0;
  }
  if (at > 254) {
    return bitcast<f32>((bits & 0x80000000u) | 0x7f7fffffu);
  }
  return bitcast<f32>((bits & 0x807fffffu) | (u32(at) << 23u));
}

// `x` as a float from 0.7071 up to 1.4142 times a power of two: the one ...
fn anicel_host_left_part(x: f32) -> f32 {
  let bits = (bitcast<u32>(x) & 0x7fffffu) | 0x3f800000u;
  return bitcast<f32>(select(bits, bits - 0x800000u, bits > 0x3fb504f3u));
}

// ... and the other.
fn anicel_host_left_power(x: f32) -> i32 {
  let bits = bitcast<u32>(x);
  let past = ((bits & 0x7fffffu) | 0x3f800000u) > 0x3fb504f3u;
  return i32((bits >> 23u) & 255u) - 127 + select(0, 1, past);
}

// `x` as what is from a half up to one times a power of two, as `frexp` has
// it: the one ...
fn anicel_host_left_half_part(x: f32) -> f32 {
  return bitcast<f32>(select((bitcast<u32>(x) & 0x807fffffu) | 0x3f000000u, 0u, x == 0.0));
}

// ... and the other.
fn anicel_host_left_half_power(x: f32) -> i32 {
  return select(i32((bitcast<u32>(x) >> 23u) & 255u) - 126, 0, x == 0.0);
}

fn anicel_host_same_from_u32(v: u32) -> f32 {
  if (v <= 0x1000000u) {
    return anicel_host_left_few(v);
  }
  return anicel_host_left_few(v >> 16u) * 65536.0 + anicel_host_left_few(v & 0xffffu);
}

fn anicel_host_same_from_i32(v: i32) -> f32 {
  let bits = bitcast<u32>(v);
  if (v < 0) {
    return -anicel_host_same_from_u32(0u - bits);
  }
  return anicel_host_same_from_u32(bits);
}

fn anicel_host_same_remainder(a: f32, b: f32) -> f32 {
  return a - b * trunc(a / b);
}

// ── The builtins ─────────────────────────────────────────────────────────
// The polynomials are Stephen Moshier's, of Cephes' single precision
// (sinf, expf, exp2f, atanf, asinf, tanhf, sinhf, asinhf, acoshf, atanhf).

fn anicel_host_light_wave(x: f32, ahead: u32) -> f32 {
  let turns = floor(x * 0.63661975 + 0.5);
  let near = ((x - turns * 1.5703125) - turns * 4.837512969970703e-4) - turns * 7.549789948768648e-8;
  let r = clamp(near, -1.0, 1.0);
  let quarter = (bitcast<u32>(i32(clamp(turns, -8388608.0, 8388608.0))) + ahead) & 3u;
  let z = r * r;
  let s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1) * z * r + r;
  let c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2) * z * z - 0.5 * z + 1.0;
  let w = select(s, c, (quarter & 1u) == 1u);
  return select(w, -w, quarter >= 2u);
}

fn anicel_host_same_sin(x: f32) -> f32 {
  return anicel_host_left_held1(anicel_host_light_wave(x, 0u));
}

fn anicel_host_same_cos(x: f32) -> f32 {
  return anicel_host_left_held1(anicel_host_light_wave(x, 1u));
}

fn anicel_host_same_tan(x: f32) -> f32 {
  return anicel_host_same_sin(x) / anicel_host_same_cos(x);
}

fn anicel_host_light_exp2(x: f32) -> f32 {
  let held = clamp(x, -300.0, 300.0);
  let k = floor(held + 0.5);
  let f = held - k;
  let p = ((((1.535336188319500e-4 * f + 1.339887440266574e-3) * f + 9.618437357674640e-3) * f
    + 5.550332471162809e-2) * f + 2.402264791363012e-1) * f + 6.931472028550421e-1;
  return anicel_host_left_scaled(p * f + 1.0, i32(k));
}

fn anicel_host_same_exp2(x: f32) -> f32 {
  return anicel_host_light_exp2(x);
}

fn anicel_host_light_exp(x: f32) -> f32 {
  let held = clamp(x, -200.0, 200.0);
  let k = floor(held * 1.44269504 + 0.5);
  let r = (held - k * 0.693359375) + k * 2.12194440e-4;
  let p = ((((1.9875691500e-4 * r + 1.3981999507e-3) * r + 8.3334519073e-3) * r + 4.1665795894e-2) * r
    + 1.6666665459e-1) * r + 5.0000001201e-1;
  return anicel_host_left_scaled(p * r * r + r + 1.0, i32(k));
}

fn anicel_host_same_exp(x: f32) -> f32 {
  return anicel_host_light_exp(x);
}

// By the series of the inverse hyperbolic tangent: ln((1 + s) / (1 - s)) is
// 2 (s + s^3 / 3 + s^5 / 5 + ...).
fn anicel_host_light_log2(x: f32) -> f32 {
  let m = anicel_host_left_part(x);
  let s = (m - 1.0) / (m + 1.0);
  let z = s * s;
  let p = ((((0.11111111 * z + 0.14285715) * z + 0.2) * z + 0.33333334) * z) * s + s;
  return p * 2.8853900 + anicel_host_same_from_i32(anicel_host_left_power(x));
}

// Of zero and what is below it, the least there is.
fn anicel_host_same_log2(x: f32) -> f32 {
  return select(anicel_host_left_held1(anicel_host_light_log2(x)), -3.4028235e38, x <= 0.0);
}

fn anicel_host_same_log(x: f32) -> f32 {
  return anicel_host_same_log2(x) * 0.6931472;
}

// Anything to the 0 is 1; of what is below zero, 0.
fn anicel_host_same_pow(x: f32, y: f32) -> f32 {
  if (y == 0.0) {
    return 1.0;
  }
  if (x <= 0.0) {
    return select(0.0, 3.4028235e38, x == 0.0 && y < 0.0);
  }
  return anicel_host_same_exp2(y * anicel_host_same_log2(x));
}

fn anicel_host_light_atan(x: f32) -> f32 {
  let size = abs(x);
  var base = 0.0;
  var near = size;
  if (size > 2.4142135) {
    base = 1.5707964;
    near = -1.0 / size;
  } else if (size > 0.41421357) {
    base = 0.7853982;
    near = (size - 1.0) / (size + 1.0);
  }
  let z = near * near;
  let y = base + (((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z - 3.33329491539e-1) * z * near
    + near;
  return select(y, -y, x < 0.0);
}

fn anicel_host_same_atan(x: f32) -> f32 {
  return anicel_host_left_held1(anicel_host_light_atan(x));
}

// The angle of the point (`x`, `y`); 0 where that is none.
fn anicel_host_same_atan2(y: f32, x: f32) -> f32 {
  if (x == 0.0 && y == 0.0) {
    return 0.0;
  }
  if (abs(y) > abs(x)) {
    return select(-1.5707964, 1.5707964, y > 0.0) - anicel_host_same_atan(x / y);
  }
  let near = anicel_host_same_atan(y / x);
  return select(near, near + select(3.1415927, -3.1415927, y < 0.0), x < 0.0);
}

// The arc sine of what is from 0 to a half.
fn anicel_host_light_arc(x: f32) -> f32 {
  let z = x * x;
  return ((((4.2163199048e-2 * z + 2.4181311049e-2) * z + 4.5470025998e-2) * z + 7.4953002686e-2) * z
    + 1.6666752422e-1) * z * x + x;
}

fn anicel_host_same_asin(x: f32) -> f32 {
  let size = min(abs(x), 1.0);
  var y = 0.0;
  if (size > 0.5) {
    y = 1.5707964 - 2.0 * anicel_host_left_held1(anicel_host_light_arc(sqrt(0.5 * (1.0 - size))));
  } else {
    y = anicel_host_left_held1(anicel_host_light_arc(size));
  }
  return select(y, -y, x < 0.0);
}

fn anicel_host_same_acos(x: f32) -> f32 {
  if (abs(x) <= 0.5) {
    return 1.5707964 - anicel_host_same_asin(x);
  }
  let half = 2.0 * anicel_host_left_held1(anicel_host_light_arc(sqrt(0.5 * (1.0 - min(abs(x), 1.0)))));
  return select(half, 3.1415927 - half, x < 0.0);
}

fn anicel_host_light_sinh(x: f32) -> f32 {
  let z = x * x;
  return ((2.03721912945e-4 * z + 8.33028376239e-3) * z + 1.66667160211e-1) * z * x + x;
}

fn anicel_host_same_sinh(x: f32) -> f32 {
  let size = abs(x);
  if (size <= 1.0) {
    return anicel_host_left_held1(anicel_host_light_sinh(x));
  }
  let half = anicel_host_same_exp(size - 0.6931472);
  let y = half - 0.25 / half;
  return select(y, -y, x < 0.0);
}

fn anicel_host_same_cosh(x: f32) -> f32 {
  let half = anicel_host_same_exp(abs(x) - 0.6931472);
  return half + 0.25 / half;
}

fn anicel_host_light_tanh(x: f32) -> f32 {
  let z = x * x;
  return ((((-5.70498872745e-3 * z + 2.06390887954e-2) * z - 5.37397155531e-2) * z + 1.33314422036e-1) * z
    - 3.33332819422e-1) * z * x + x;
}

fn anicel_host_same_tanh(x: f32) -> f32 {
  let size = abs(x);
  if (size < 0.625) {
    return anicel_host_left_held1(anicel_host_light_tanh(x));
  }
  let y = 1.0 - 2.0 / (anicel_host_same_exp(2.0 * min(size, 40.0)) + 1.0);
  return select(y, -y, x < 0.0);
}

fn anicel_host_light_asinh(x: f32) -> f32 {
  let z = x * x;
  return (((2.0122003309e-2 * z - 4.2699340972e-2) * z + 7.4847586088e-2) * z - 1.6666288134e-1) * z * x + x;
}

fn anicel_host_same_asinh(x: f32) -> f32 {
  let size = abs(x);
  if (size < 0.5) {
    return anicel_host_left_held1(anicel_host_light_asinh(x));
  }
  var y = 0.0;
  if (size > 1500.0) {
    y = anicel_host_same_log(size) + 0.6931472;
  } else {
    y = anicel_host_same_log(size + sqrt(size * size + 1.0));
  }
  return select(y, -y, x < 0.0);
}

fn anicel_host_light_acosh(z: f32) -> f32 {
  return (((1.7596881071e-3 * z - 7.5272886713e-3) * z + 2.6454905019e-2) * z - 1.1784741703e-1) * z + 1.4142135263;
}

// Of what is below 1, 0.
fn anicel_host_same_acosh(x: f32) -> f32 {
  if (x <= 1.0) {
    return 0.0;
  }
  if (x > 1500.0) {
    return anicel_host_same_log(x) + 0.6931472;
  }
  let z = x - 1.0;
  if (z < 0.5) {
    return anicel_host_light_acosh(z) * sqrt(z);
  }
  return anicel_host_same_log(x + sqrt(z * (x + 1.0)));
}

fn anicel_host_light_atanh(x: f32) -> f32 {
  let z = x * x;
  return ((((1.81740078349e-1 * z + 8.24370301058e-2) * z + 1.46691431730e-1) * z + 1.99782164500e-1) * z
    + 3.33337300303e-1) * z * x + x;
}

// Of 1 and what is past it, the largest there is.
fn anicel_host_same_atanh(x: f32) -> f32 {
  let size = abs(x);
  if (size < 0.5) {
    return anicel_host_left_held1(anicel_host_light_atanh(x));
  }
  var y = 3.4028235e38;
  if (size < 1.0) {
    y = 0.5 * anicel_host_same_log((1.0 + size) / (1.0 - size));
  }
  return select(y, -y, x < 0.0);
}

fn anicel_host_same_inverse_root(x: f32) -> f32 {
  return 1.0 / sqrt(x);
}

fn anicel_host_same_fract(x: f32) -> f32 {
  return x - floor(x);
}

fn anicel_host_same_mix(a: f32, b: f32, part: f32) -> f32 {
  return a * (1.0 - part) + b * part;
}

fn anicel_host_same_fma(a: f32, b: f32, c: f32) -> f32 {
  return a * b + c;
}

fn anicel_host_same_radians(x: f32) -> f32 {
  return x * 0.017453292;
}

fn anicel_host_same_degrees(x: f32) -> f32 {
  return x * 57.29578;
}

fn anicel_host_same_smoothstep(low: f32, high: f32, x: f32) -> f32 {
  let t = min(max((x - low) / (high - low), 0.0), 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn anicel_host_same_dot2(a: vec2<f32>, b: vec2<f32>) -> f32 {
  return a.x * b.x + a.y * b.y;
}

fn anicel_host_same_dot3(a: vec3<f32>, b: vec3<f32>) -> f32 {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

fn anicel_host_same_dot4(a: vec4<f32>, b: vec4<f32>) -> f32 {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

fn anicel_host_same_length1(a: f32) -> f32 {
  return abs(a);
}

fn anicel_host_same_length2(a: vec2<f32>) -> f32 {
  return sqrt(anicel_host_same_dot2(a, a));
}

fn anicel_host_same_length3(a: vec3<f32>) -> f32 {
  return sqrt(anicel_host_same_dot3(a, a));
}

fn anicel_host_same_length4(a: vec4<f32>) -> f32 {
  return sqrt(anicel_host_same_dot4(a, a));
}

fn anicel_host_same_distance1(a: f32, b: f32) -> f32 {
  return abs(a - b);
}

fn anicel_host_same_distance2(a: vec2<f32>, b: vec2<f32>) -> f32 {
  return anicel_host_same_length2(a - b);
}

fn anicel_host_same_distance3(a: vec3<f32>, b: vec3<f32>) -> f32 {
  return anicel_host_same_length3(a - b);
}

fn anicel_host_same_distance4(a: vec4<f32>, b: vec4<f32>) -> f32 {
  return anicel_host_same_length4(a - b);
}

// Of no length, zero.
fn anicel_host_same_normalize2(a: vec2<f32>) -> vec2<f32> {
  return a * (1.0 / anicel_host_same_length2(a));
}

fn anicel_host_same_normalize3(a: vec3<f32>) -> vec3<f32> {
  return a * (1.0 / anicel_host_same_length3(a));
}

fn anicel_host_same_normalize4(a: vec4<f32>) -> vec4<f32> {
  return a * (1.0 / anicel_host_same_length4(a));
}

fn anicel_host_same_cross3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return a.yzx * b.zxy - a.zxy * b.yzx;
}

fn anicel_host_same_face_forward2(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec2<f32> {
  return select(-a, a, anicel_host_same_dot2(b, c) < 0.0);
}

fn anicel_host_same_face_forward3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  return select(-a, a, anicel_host_same_dot3(b, c) < 0.0);
}

fn anicel_host_same_face_forward4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) -> vec4<f32> {
  return select(-a, a, anicel_host_same_dot4(b, c) < 0.0);
}

fn anicel_host_same_reflect2(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return a - 2.0 * anicel_host_same_dot2(b, a) * b;
}

fn anicel_host_same_reflect3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return a - 2.0 * anicel_host_same_dot3(b, a) * b;
}

fn anicel_host_same_reflect4(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return a - 2.0 * anicel_host_same_dot4(b, a) * b;
}

// How much of the normal a refraction takes, given what the two come to —
// and whether it is none, all of it turned back.
fn anicel_host_same_bent(along: f32, eta: f32) -> vec2<f32> {
  let k = 1.0 - eta * eta * (1.0 - along * along);
  return vec2<f32>(eta * along + sqrt(k), select(1.0, 0.0, k < 0.0));
}

fn anicel_host_same_refract2(a: vec2<f32>, b: vec2<f32>, eta: f32) -> vec2<f32> {
  let bent = anicel_host_same_bent(anicel_host_same_dot2(b, a), eta);
  return (eta * a - bent.x * b) * bent.y;
}

fn anicel_host_same_refract3(a: vec3<f32>, b: vec3<f32>, eta: f32) -> vec3<f32> {
  let bent = anicel_host_same_bent(anicel_host_same_dot3(b, a), eta);
  return (eta * a - bent.x * b) * bent.y;
}

fn anicel_host_same_refract4(a: vec4<f32>, b: vec4<f32>, eta: f32) -> vec4<f32> {
  let bent = anicel_host_same_bent(anicel_host_same_dot4(b, a), eta);
  return (eta * a - bent.x * b) * bent.y;
}

fn anicel_host_same_determinant2(m: mat2x2<f32>) -> f32 {
  return m[0].x * m[1].y - m[0].y * m[1].x;
}

fn anicel_host_same_determinant3(m: mat3x3<f32>) -> f32 {
  return anicel_host_same_dot3(m[0], anicel_host_same_cross3(m[1], m[2]));
}

// By the pairs of the first two columns' rows, each times the last two's
// pair of the rows it leaves.
fn anicel_host_same_determinant4(m: mat4x4<f32>) -> f32 {
  let near = m[0].xxx * m[1].yzw - m[0].yzw * m[1].xxx;
  let far = m[0].yyz * m[1].zww - m[0].zww * m[1].yyz;
  let other_near = m[2].xxx * m[3].yzw - m[2].yzw * m[3].xxx;
  let other_far = m[2].yyz * m[3].zww - m[2].zww * m[3].yyz;
  return near.x * other_far.z - near.y * other_far.y + near.z * other_far.x
    + far.x * other_near.z - far.y * other_near.y + far.z * other_near.x;
}

// A float a byte or two of a word stands for, and the word again.
fn anicel_host_same_pack4x8unorm(e: vec4<f32>) -> u32 {
  let v = vec4<u32>(floor(min(max(e, vec4<f32>(0.0)), vec4<f32>(1.0)) * 255.0 + 0.5));
  return v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
}

fn anicel_host_same_pack4x8snorm(e: vec4<f32>) -> u32 {
  let v = bitcast<vec4<u32>>(vec4<i32>(floor(min(max(e, vec4<f32>(-1.0)), vec4<f32>(1.0)) * 127.0 + 0.5)));
  return (v.x & 255u) | ((v.y & 255u) << 8u) | ((v.z & 255u) << 16u) | (v.w << 24u);
}

fn anicel_host_same_pack2x16unorm(e: vec2<f32>) -> u32 {
  let v = vec2<u32>(floor(min(max(e, vec2<f32>(0.0)), vec2<f32>(1.0)) * 65535.0 + 0.5));
  return v.x | (v.y << 16u);
}

fn anicel_host_same_pack2x16snorm(e: vec2<f32>) -> u32 {
  let v = bitcast<vec2<u32>>(vec2<i32>(floor(min(max(e, vec2<f32>(-1.0)), vec2<f32>(1.0)) * 32767.0 + 0.5)));
  return (v.x & 65535u) | (v.y << 16u);
}

fn anicel_host_same_unpack4x8unorm(e: u32) -> vec4<f32> {
  return vec4<f32>(
    anicel_host_left_few(e & 255u),
    anicel_host_left_few((e >> 8u) & 255u),
    anicel_host_left_few((e >> 16u) & 255u),
    anicel_host_left_few(e >> 24u),
  ) / 255.0;
}

fn anicel_host_same_unpack4x8snorm(e: u32) -> vec4<f32> {
  let v = bitcast<vec4<i32>>(vec4<u32>(e << 24u, e << 16u, e << 8u, e)) >> vec4<u32>(24u);
  let whole = vec4<f32>(
    anicel_host_same_from_i32(v.x),
    anicel_host_same_from_i32(v.y),
    anicel_host_same_from_i32(v.z),
    anicel_host_same_from_i32(v.w),
  );
  return max(whole / 127.0, vec4<f32>(-1.0));
}

// The sixteen bits of the half float nearest to `x`, the even one of two as
// near; past the largest, the largest.
fn anicel_host_left_half_of(x: f32) -> u32 {
  let bits = bitcast<u32>(x);
  let size = bits & 0x7fffffffu;
  let whole = size - 0x38000000u;
  let near = min((whole + 0xfffu + ((whole >> 13u) & 1u)) >> 13u, 0x7bffu);
  // Below its least of full precision, so many of its least steps.
  let steps = u32(round(bitcast<f32>(size) * 16777216.0));
  return select(near, steps, size < 0x38800000u) | ((bits >> 16u) & 0x8000u);
}

// The float that the sixteen bits of a half float are, exactly; the largest
// where they are none.
fn anicel_host_same_of_half(half: u32) -> f32 {
  let size = half & 0x7fffu;
  let steps = bitcast<u32>(f32(size) * 5.9604644775390625e-8);
  let near = select((size << 13u) + 0x38000000u, steps, size < 0x400u);
  let kept = select(near, 0x7f7fffffu, size >= 0x7c00u);
  return bitcast<f32>(kept | ((half & 0x8000u) << 16u));
}

fn anicel_host_same_quantized(x: f32) -> f32 {
  return anicel_host_same_of_half(anicel_host_left_half_of(x));
}

fn anicel_host_same_pack2x16float(e: vec2<f32>) -> u32 {
  return anicel_host_left_half_of(e.x) | (anicel_host_left_half_of(e.y) << 16u);
}

fn anicel_host_same_unpack2x16float(e: u32) -> vec2<f32> {
  return vec2<f32>(anicel_host_same_of_half(e & 0xffffu), anicel_host_same_of_half(e >> 16u));
}

fn anicel_host_same_unpack2x16unorm(e: u32) -> vec2<f32> {
  return vec2<f32>(anicel_host_left_few(e & 65535u), anicel_host_left_few(e >> 16u)) / 65535.0;
}

fn anicel_host_same_unpack2x16snorm(e: u32) -> vec2<f32> {
  let v = bitcast<vec2<i32>>(vec2<u32>(e << 16u, e)) >> vec2<u32>(16u);
  return max(vec2<f32>(anicel_host_same_from_i32(v.x), anicel_host_same_from_i32(v.y)) / 32767.0, vec2<f32>(-1.0));
}
