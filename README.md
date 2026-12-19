# Anicel fx plugin SDK — spec 2

Write effects for Anicel as GPU kernels. A plugin is one compute shader in
WGSL, `plugin.wgsl`, and what it says of itself, `plugin.json`, packed into
an `.anifx`. Anicel runs the shader on the GPU of every device it runs on —
Windows, Mac, Linux, Android, iPad and iPhone — in integers alone, so every
device draws the same picture.

| Here | What it is |
| --- | --- |
| `anicel_fx/` | The `anicel-fx` command — `check` and `pack` — and `examples/`, seven plugins ([The examples](#the-examples)). Copy an example's folder to start your own. |
| `fx_wgsl/` | What Anicel itself reads a plugin with: the check, the counting that stops a plugin that never ends, the CPU run, and `src/prelude.wgsl`, the functions a plugin calls. Its documentation (`cargo doc --open` in that folder) is the spec in full — this page only walks around it. |

The SDK is MIT ([LICENSE](LICENSE)); each folder carries the same text in
its own `LICENSE`, for its crate. Neither covers the Anicel app.

## Install the command

You need Rust 1.88 or later (`rustup`). In this folder:

```sh
cargo install --path anicel_fx
```

That puts `anicel-fx` on your PATH. It checks a shader with the same source
Anicel checks with, so it refuses what Anicel refuses, in the same words.

## Make the file

```sh
anicel-fx check anicel_fx/examples/shadow
anicel-fx pack anicel_fx/examples/shadow
```

`check` says `ok`, the first Anicel that reads the plugin
([Versions](#versions)), and under it what a turn of each loop spends —
what [`anicel_spends`](#pluginwgsl) adds up —, or where Anicel would refuse
the shader and why —
``plugin.wgsl:26:7: name `cast` is a reserved keyword``. `pack` checks it,
then writes `shadow.anifx` here — named for the folder, or the file you
name after it: a zip of the folder's `plugin.wgsl` and `plugin.json`, the
Anicel it needs written in the last.

## Install it in Anicel

Open the `.anifx` with Anicel's **Open**, as any file. Before anything is
installed Anicel reads the description, checks the shader and shows the
plugin's name, maker and parameters — or why it is no plugin. Installed,
the plugin is offered in the timeline's **Effects** menu, under **Plugins on
this device**, as **Add** and its name, and its parameters are keyed,
graphed and linked as the app's own effects are.

## Writing a plugin

### plugin.wgsl

```wgsl
@compute @workgroup_size(16, 16)
fn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) { … }

fn anicel_reach() -> u32 { … }

fn anicel_spends() -> u32 { … }  // if a pixel loops
```

- `anicel_render` runs once for each pixel of the output, and writes that
  pixel.
- `anicel_reach` says how many pixels past each edge the effect reads — a
  shadow, a glow, a blur. The input is that much wider each way, so the
  effect has room.
- `anicel_spends`, which a plugin may leave out, says the most a pixel
  spends in its loops for the values it is given. Anicel hands the GPU as
  much of the picture at a time as it would finish soon were every pixel to
  spend all it may, so an effect that says how little it spends is drawn in
  fewer pieces, and faster. Add up what the turns of your loops come to, as
  `anicel-fx check` gives them, and say about twice that: a pixel that
  spends more than it says is cut. It is asked before the picture is there,
  as `anicel_reach` is. A plugin with no loop spends nothing, and need not
  say so.

Everything else comes through the host's functions, which Anicel appends
after your source (`fx_wgsl/src/prelude.wgsl`):

| Function | |
| --- | --- |
| `anicel_here() -> vec2<i32>` | The canvas place of the pixel this invocation writes. |
| `anicel_in(x: i32, y: i32) -> u32` | The input's pixel at a canvas place — transparent outside it. |
| `anicel_row(slot: i32, x: i32, y: i32) -> u32` | The pixel of the layer a layer value names — transparent where it names none. |
| `anicel_value(i: i32, k: i32) -> i32` | Word `k` (0 to 3) of value `i`, in the order of `"params"`. |
| `anicel_out(rgba: u32)` | Writes this invocation's pixel. |
| `anicel_frame()`, `anicel_time()`, `anicel_rate()`, `anicel_scale()` | The frame's number; its time in seconds; the frames a second; the output pixels a canvas pixel — the last three Q.16. |

Things every plugin meets:

- **Integers only.** No float type or value anywhere: the values cross as
  integers once, so every device draws the same picture. A number, an
  angle and a point are Q.16 (`65536` is one); a color is 16 bits a
  channel — r, g, b, a in words 0 to 3; a checkbox 0 or 1; a menu its
  choice's place; a layer its slot, or -1 where it names none.
- **Pixels are straight RGBA8**, one `u32` each: `unpack4xU8` gives r, g,
  b, a as x, y, z, w, and `pack4xU8` makes one. Mix colors weighed by their
  alpha, as Shadow does.
- **Values are canvas pixels; pictures are output pixels.** A draft renders
  at a scale below 1 — multiply a distance by `anicel_scale()`, as Shadow
  and Box blur do.
- **Loops are counted.** A pixel has a share to spend — the limit in
  Anicel's preferences, or what `anicel_spends` says where that is less —,
  and a loop that spends it is cut, at the same turn on every device: a
  plugin that never ends cannot stall Anicel.
- **A group may share.** `anicel_render` may use workgroup memory,
  `workgroupBarrier` and atomic add, min and max, in groups of 256
  invocations at most. Where the groups fall on the canvas is the host's
  to choose, run by run: share to draw faster, never to draw otherwise —
  Shared box blur draws what Box blur draws.
- **The `anicel_` names are the host's**, but `anicel_render`,
  `anicel_reach` and `anicel_spends`.
- **Frames come in any order**, and there is no clock: a frame draws the
  same picture whenever it is asked for. Use `anicel_frame()` and
  `anicel_time()`, as Blink does.

`fx_wgsl/src/check.rs` says the rules in full.

### plugin.json

UTF-8 JSON — Shadow's:

```json
{
  "spec": 2,
  "id": "com.example.shadow",
  "name": "Shadow",
  "vendor": "Anicel SDK example",
  "version": "1.0.0",
  "can": ["gpu"],
  "params": [
    {"id": "x", "kind": "number", "label": "Offset X",
     "default": 8, "min": -200, "max": 200},
    {"id": "y", "kind": "number", "label": "Offset Y",
     "default": 8, "min": -200, "max": 200},
    {"id": "color", "kind": "color", "label": "Color",
     "default": [0, 0, 0, 0.6]}
  ]
}
```

The kinds are the app's own:

| Kind | Fields |
| --- | --- |
| `number`, `angle` | `default`, `min`, `max` |
| `color` | `default`: r, g, b, a, each 0 to 1 |
| `point` | — |
| `checkbox` | `default`: `true` or `false` |
| `menu` | `choices`: `{"id", "label"}` each; `default`: a choice's place |
| `layer` | — |

A description Anicel cannot read whole is no plugin — the app makes nothing
up for it. `anicel-fx` does not read the description: Anicel does, when you
open the file. `pack` adds one line at its end, the Anicel the plugin needs
(`"anicel": "1.0.1"`): you write none.

## The examples

Each folder in `anicel_fx/examples` is a whole plugin; between them they
call every host function and read every kind of value.

| Example | What it shows |
| --- | --- |
| `invert` | The least a plugin is: a pixel in, a pixel out. |
| `shadow` | Values of a few kinds, a reach, the canvas's scale, and mixing straight pixels. |
| `blur` | Box blur: a counted loop, and a reach and a spend a value sets. |
| `layer` | Fill from a layer: reading the layer a value names. |
| `iris` | The other kinds — a point, a menu, an angle and a checkbox — and turning by an angle in integers alone. |
| `blink` | The moment: the frame's number, its time and the frames a second. |
| `shared_blur` | Shared box blur: a group's memory and its barrier. |

## Versions

This is spec 2. An Anicel runs every plugin that uses what it or an older
one brought; what came later, it does not know:

| Since Anicel | |
| --- | --- |
| 1.0.0 | Spec 2 |
| 1.0.1 | `anicel_spends` |

`anicel-fx` knows this table. `check` says the first Anicel that reads your
plugin, and `pack` writes it in the file, so an Anicel older than that says
which one is needed instead of opening it. Anicel 1.0.0 does not read that
line yet: it refuses the shader. A plugin that leaves `anicel_spends` out
runs there too.

Spec 1's plugins — WebAssembly modules — are not read.
