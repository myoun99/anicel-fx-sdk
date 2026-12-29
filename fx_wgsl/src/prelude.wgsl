// ── The host's part of every plugin (fx spec 2) ──────────────────────────
// Appended after the plugin's own source, so a refusal's line is the
// plugin's line. A plugin reaches the pictures, its values and the moment
// through the `anicel_` functions below and nothing else: the bindings and
// every `anicel_host_` name are the host's, and the check refuses a plugin
// that names one (check.rs).

// What the host hands one run. Places are canvas pixels, in the output's
// pixels; a picture is one u32 per pixel, the engine pool's straight RGBA8
// word. A value is four i32s: number and angle Q.16, a point Q.16 canvas
// pixels, a color 16 bits a channel, a checkbox 0 or 1, a menu its choice's
// place, a layer its plane's slot or -1 (design 1/3 and ③).
struct AnicelFrame {
  out_origin: vec2<i32>,
  out_size: vec2<i32>,
  in_origin: vec2<i32>,
  in_size: vec2<i32>,
  rows: i32,
  values: i32,
  frame: i32,
  time_q16: i32,
  rate_q16: i32,
  scale_q16: i32,
  fuel: u32,
  // Zero, which no compiler can know: count.rs adds it to a product that
  // is shifted down.
  spare: u32,
  // The first group of the chunk this dispatch runs, across and down: a
  // run is dispatched in chunks (gpu_engine's kernels/plugin), and the
  // render's ids are the whole run's (count.rs adds this to them).
  chunk: vec2<u32>,
  size: vec2<i32>,
}

@group(0) @binding(0) var<uniform> anicel_host_frame: AnicelFrame;
@group(0) @binding(1) var<storage, read> anicel_host_input: array<u32>;
@group(0) @binding(2) var<storage, read_write> anicel_host_output: array<u32>;
// The values, then the values again as floats (`anicel_float`).
@group(0) @binding(3) var<storage, read> anicel_host_values: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read> anicel_host_rows: array<u32>;
@group(0) @binding(5) var<storage, read_write> anicel_host_told: AnicelTold;

// What a run tells the host back: whether it was cut, and the farthest any
// invocation asked a picture for from its own pixel — across or down,
// whichever is more (frame.rs's `TOLD`). A pixel farther than that from
// every input pixel that changed asks what it asked before, so draws what
// it drew (gpu_engine's kernels/plugin, card first-ink ②).
struct AnicelTold {
  cut: atomic<u32>,
  far: atomic<u32>,
}

var<private> anicel_host_here: vec2<i32>;
var<private> anicel_host_fuel: u32;
// The farthest this invocation asked a picture for, which it has told.
var<private> anicel_host_far: u32;
// Whether any invocation of this group was cut: what a loop that waits at
// a barrier breaks on, so the group leaves it together (Q6 ⓐ).
var<workgroup> anicel_host_group_cut: atomic<u32>;

// The place of (x, y) in a plane at `origin` of `size`, or -1 outside it.
fn anicel_host_place(origin: vec2<i32>, size: vec2<i32>, x: i32, y: i32) -> i32 {
  let px = x - origin.x;
  let py = y - origin.y;
  if (px < 0 || py < 0 || px >= size.x || py >= size.y) {
    return -1;
  }
  return py * size.x + px;
}

// Called first in `anicel_render` (count.rs puts the call there). An
// invocation that enters a run already cut has nothing to spend, so its
// first charge cuts it (an-endless-plugin-stalls-the-app 11-10 16:44 ③):
// the chunks after a cut cost a turn a pixel, not their share. ⛔No
// `return` here — a branch before the plugin's barriers, which the
// uniformity check refuses.
fn anicel_host_enter(at: vec3<u32>) {
  anicel_host_here = anicel_host_frame.out_origin + vec2<i32>(at.xy);
  anicel_host_fuel = select(anicel_host_frame.fuel, 0u, atomicLoad(&anicel_host_told.cut) != 0u);
}

// Called at the top of every loop of the plugin's with what one turn costs
// (count.rs): spends it from this invocation's share, or marks the run cut
// and answers true — the loop breaks, and every loop after breaks on its
// first turn, so the invocation ends. Its group is marked cut too.
fn anicel_host_spend(cost: u32) -> bool {
  if (anicel_host_fuel < cost) {
    anicel_host_fuel = 0u;
    atomicMax(&anicel_host_told.cut, 1u);
    atomicMax(&anicel_host_group_cut, 1u);
    return true;
  }
  anicel_host_fuel = anicel_host_fuel - cost;
  return false;
}

// The charge of a loop of the render that waits at a barrier (count.rs):
// each invocation spends from its own share as above, and the whole group
// breaks once any of it was cut — read at a barrier, so alike in all.
fn anicel_host_spend_together(cost: u32) -> bool {
  _ = anicel_host_spend(cost);
  return workgroupUniformLoad(&anicel_host_group_cut) != 0u;
}

// A plugin's builtins over four bytes in a word, which count.rs calls
// through these: each written out in 32-bit shifts, as WGSL defines it,
// so that every device compiles the same 32-bit code for it (count.rs
// says why). The lowest byte is the first component.
fn anicel_host_pack4xU8(v: vec4<u32>) -> u32 {
  return (v.x & 255u) | ((v.y & 255u) << 8u) | ((v.z & 255u) << 16u) | (v.w << 24u);
}

fn anicel_host_pack4xU8Clamp(v: vec4<u32>) -> u32 {
  return anicel_host_pack4xU8(min(v, vec4<u32>(255u)));
}

// A signed component's lowest 8 bits, as two's complement keeps them.
fn anicel_host_pack4xI8(v: vec4<i32>) -> u32 {
  return anicel_host_pack4xU8(bitcast<vec4<u32>>(v));
}

fn anicel_host_pack4xI8Clamp(v: vec4<i32>) -> u32 {
  return anicel_host_pack4xI8(clamp(v, vec4<i32>(-128), vec4<i32>(127)));
}

fn anicel_host_unpack4xU8(e: u32) -> vec4<u32> {
  return vec4<u32>(e & 255u, (e >> 8u) & 255u, (e >> 16u) & 255u, e >> 24u);
}

// Each byte moved to the top, then shifted down with its sign.
fn anicel_host_unpack4xI8(e: u32) -> vec4<i32> {
  let top = vec4<u32>(e << 24u, e << 16u, e << 8u, e);
  return bitcast<vec4<i32>>(top) >> vec4<u32>(24u);
}

fn anicel_host_dot4U8Packed(e1: u32, e2: u32) -> u32 {
  return dot(anicel_host_unpack4xU8(e1), anicel_host_unpack4xU8(e2));
}

fn anicel_host_dot4I8Packed(e1: u32, e2: u32) -> i32 {
  return dot(anicel_host_unpack4xI8(e1), anicel_host_unpack4xI8(e2));
}

// The canvas place of the pixel this invocation writes.
fn anicel_here() -> vec2<i32> {
  return anicel_host_here;
}

// Called first in `anicel_in` and `anicel_row` with the place asked for,
// wherever it lies: its distance from this invocation's pixel, told where
// it is the farthest yet. Each side's distance is taken in u32, exact for
// any two places; the told one is read first, so most invocations of a
// run that asks alike change no shared word.
fn anicel_host_ask(x: i32, y: i32) {
  let here = anicel_host_here;
  let across = select(u32(here.x) - u32(x), u32(x) - u32(here.x), x >= here.x);
  let down = select(u32(here.y) - u32(y), u32(y) - u32(here.y), y >= here.y);
  let far = max(across, down);
  if (far > anicel_host_far) {
    anicel_host_far = far;
    if (far > atomicLoad(&anicel_host_told.far)) {
      atomicMax(&anicel_host_told.far, far);
    }
  }
}

// The input's pixel at canvas place (x, y); transparent outside the input,
// as spec 1's `Picture::at` answered None there.
fn anicel_in(x: i32, y: i32) -> u32 {
  anicel_host_ask(x, y);
  let at = anicel_host_place(anicel_host_frame.in_origin, anicel_host_frame.in_size, x, y);
  if (at < 0) {
    return 0u;
  }
  return anicel_host_input[at];
}

// The pixel at canvas place (x, y) of the layer in `slot` (a layer value);
// transparent outside it and for a slot that names no layer.
fn anicel_row(slot: i32, x: i32, y: i32) -> u32 {
  anicel_host_ask(x, y);
  if (slot < 0 || slot >= anicel_host_frame.rows) {
    return 0u;
  }
  let at = anicel_host_place(anicel_host_frame.in_origin, anicel_host_frame.in_size, x, y);
  if (at < 0) {
    return 0u;
  }
  let plane = anicel_host_frame.in_size.x * anicel_host_frame.in_size.y;
  return anicel_host_rows[slot * plane + at];
}

// Word `k` (0 to 3) of value `i`, in the order the plugin declares its
// parameters; 0 past either.
fn anicel_value(i: i32, k: i32) -> i32 {
  if (i < 0 || i >= anicel_host_frame.values || k < 0 || k > 3) {
    return 0;
  }
  return anicel_host_values[i][k];
}

// The input between its pixels: at (x, y), a place counted as `anicel_here`
// counts it, the four pixels around it mixed by how near each lies and
// weighed by its alpha — straight, each channel 0 to 1. At a whole place it
// is that pixel. It reads a pixel past the place, which a reach counts.
fn anicel_in_between(x: f32, y: f32) -> vec4<f32> {
  let corner = floor(vec2<f32>(x, y));
  let at = vec2<i32>(corner);
  return anicel_host_mixed(
    vec2<f32>(x, y) - corner,
    vec4<u32>(
      anicel_in(at.x, at.y),
      anicel_in(at.x + 1, at.y),
      anicel_in(at.x, at.y + 1),
      anicel_in(at.x + 1, at.y + 1),
    ),
  );
}

// `anicel_row` between its pixels, as `anicel_in_between` reads the input.
fn anicel_row_between(slot: i32, x: f32, y: f32) -> vec4<f32> {
  let corner = floor(vec2<f32>(x, y));
  let at = vec2<i32>(corner);
  return anicel_host_mixed(
    vec2<f32>(x, y) - corner,
    vec4<u32>(
      anicel_row(slot, at.x, at.y),
      anicel_row(slot, at.x + 1, at.y),
      anicel_row(slot, at.x, at.y + 1),
      anicel_row(slot, at.x + 1, at.y + 1),
    ),
  );
}

// Four pixels — the corner's, the next across, the next down and the one
// past both — mixed `part` of the way across and down.
fn anicel_host_mixed(part: vec2<f32>, four: vec4<u32>) -> vec4<f32> {
  let above = mix(anicel_host_weighed(four.x), anicel_host_weighed(four.y), part.x);
  let below = mix(anicel_host_weighed(four.z), anicel_host_weighed(four.w), part.x);
  let mixed = mix(above, below, part.y);
  if (mixed.w <= 0.0) {
    return vec4<f32>();
  }
  return vec4<f32>(mixed.xyz / mixed.w, mixed.w);
}

// A pixel's channels, 0 to 1, its color weighed by its alpha.
fn anicel_host_weighed(rgba: u32) -> vec4<f32> {
  let straight = vec4<f32>(anicel_host_unpack4xU8(rgba)) / 255.0;
  return vec4<f32>(straight.xyz * straight.w, straight.w);
}

// Word `k` (0 to 3) of value `i` as a float: a number or an angle as it is
// — past what `anicel_value`'s Q.16 holds, ±32768, too —, a point's x and y
// in canvas pixels, a color's r, g, b and a from 0 to 1; 0 past either.
fn anicel_float(i: i32, k: i32) -> f32 {
  if (i < 0 || i >= anicel_host_frame.values || k < 0 || k > 3) {
    return 0.0;
  }
  return bitcast<f32>(anicel_host_values[anicel_host_frame.values + i][k]);
}

// Writes this invocation's own pixel — the one place `anicel_here` names,
// so no two invocations write one pixel.
fn anicel_out(rgba: u32) {
  let at = anicel_host_place(
    anicel_host_frame.out_origin,
    anicel_host_frame.out_size,
    anicel_host_here.x,
    anicel_host_here.y,
  );
  if (at < 0) {
    return;
  }
  anicel_host_output[at] = rgba;
}

// The whole picture's size in output pixels: its places run from (0, 0),
// and a run may draw a part of it.
fn anicel_size() -> vec2<i32> {
  return anicel_host_frame.size;
}

// The moment: the frame's number, its time in Q.16 seconds, the frame
// rate in Q.16 frames a second, and the canvas's scale in Q.16.
fn anicel_frame() -> i32 {
  return anicel_host_frame.frame;
}

fn anicel_time() -> i32 {
  return anicel_host_frame.time_q16;
}

fn anicel_rate() -> i32 {
  return anicel_host_frame.rate_q16;
}

fn anicel_scale() -> i32 {
  return anicel_host_frame.scale_q16;
}
