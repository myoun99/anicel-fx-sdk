// ── Whole numbers, alike on every device ─────────────────────────────────
// Appended after the prelude where a plugin holds a quotient, a remainder or
// a `countLeadingZeros` of whole numbers (same.rs), which are put through
// these.
//
// 🚨WHY NONE IS LEFT TO A DEVICE: Qualcomm's driver (an Adreno 740, Vulkan)
// has three things of whole numbers wrong. 🔬2026-12-30, 검증/메인PC on a
// Galaxy Tab S9 Ultra, each over all there are of 32 bits:
//
// * `a % K` and `a - a / K * K` with K a number the text says come out by a
//   multiple of K off: from 16,973,823 on by 257, from 2^30 by 5 and 10, from
//   2^31 by 3 and 6. ⛔Not the number hidden from the compiler: by one read
//   from a buffer it is wrong too, seldom, past 2^24 (4294967295 / 17318417
//   is 247, and it said 497). So these take no division of whole numbers at
//   all. 🔬They cost no more than a device's own (Arc 140V, sixty-four of
//   each over a million words: `% 3` 3.8 ms by 4.0, `/ 255` 4.7 by 6.2, by a
//   number read 3.3 by 3.7).
// * A product by a number the text says that is shifted down: it shifts the
//   number and not the product, so `(5 * x) >> 1` was twice x (2026-12-29:
//   gpu_engine's no_product_shifted_down.rs), and `((a & 0xff) * K) >> 8` is
//   wrong of every multiple of 8 from 24 on that is no power of two. By a
//   number the compiler does not know it is right: so a side of every product
//   is that (same.rs's `late`), for one may come to it by way of a variable
//   or a loop unrolled. ↩️Till 2.6.0 a zero was added to each product the
//   text shifts down.
// * `countLeadingZeros(0)` is -1.

// `a` over `b` and what is left over: the device's quotient of two floats,
// put right in whole numbers. By nothing as by one, as WGSL has it.
//
// 📐Each step of the guess is a few last places off at the most, and 0.999998
// is under one by more than all of them: so neither guess is past what it is
// of, and nothing left over is below zero. The first is short by 11,421 at
// the most, the second by less than two.
//
// ⛔Both are read through the host's zero that no compiler knows: NVIDIA's (RTX
// 4080, D3D12, 32.0.16.1088) takes a number's size (`anicel_host_whole_size`)
// to be under 2^31, which the least there is is not, and so made a float of it
// wrongly (2026-12-30, 검증/메인PC: -2147483648 / 1 was -2147479297).
fn anicel_host_left_parts(divided: u32, divides: u32) -> vec2<u32> {
  let a = divided ^ anicel_host_frame.spare;
  let by = max(divides, 1u) ^ anicel_host_frame.spare;
  let share = 0.999998 / f32(by);
  let first = u32(f32(a) * share);
  let left = a - first * by;
  let second = u32(f32(left) * share);
  let rest = left - second * by;
  let more = rest >= by;
  return vec2<u32>(first + second + select(0u, 1u, more), rest - select(0u, by, more));
}

// The zeros before the first bit of `a`: asked of no zero.
fn anicel_host_left_zeros_u32(a: u32) -> u32 {
  return countLeadingZeros(a | 1u) + select(0u, 1u, a == 0u);
}

fn anicel_host_left_zeros_i32(a: i32) -> i32 {
  return countLeadingZeros(a | 1) + select(0, 1, a == 0);
}

fn anicel_host_whole_over_u32(a: u32, b: u32) -> u32 {
  return anicel_host_left_parts(a, b).x;
}

fn anicel_host_whole_rest_u32(a: u32, b: u32) -> u32 {
  return anicel_host_left_parts(a, b).y;
}

// How far a number is from zero: the least there is, too.
fn anicel_host_whole_size(a: i32) -> u32 {
  let word = bitcast<u32>(a);
  return select(word, 0u - word, a < 0);
}

fn anicel_host_whole_over_i32(a: i32, b: i32) -> i32 {
  let size = anicel_host_left_parts(anicel_host_whole_size(a), anicel_host_whole_size(b)).x;
  return bitcast<i32>(select(size, 0u - size, (a < 0) != (b < 0)));
}

// What is left over goes the way of what is divided.
fn anicel_host_whole_rest_i32(a: i32, b: i32) -> i32 {
  let size = anicel_host_left_parts(anicel_host_whole_size(a), anicel_host_whole_size(b)).y;
  return bitcast<i32>(select(size, 0u - size, a < 0));
}
