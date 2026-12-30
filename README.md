# Anicel fx plugin SDK — spec 2

Write effects for Anicel as GPU kernels. A plugin is one compute shader in
WGSL, `plugin.wgsl`, and what it says of itself, `plugin.json`, packed into
an `.anifx`. Anicel runs the shader on the GPU of every device it runs on —
Windows, Mac, Linux, Android, iPad and iPhone.

**Will it draw the same picture on every device?** `anicel-fx check` tells
you. It names each line that another device may answer otherwise, and why. A
plugin it names no such line of draws the same picture everywhere, to the
last bit. [Alike on every device](#alike-on-every-device) says how to stay
that way, and when you need not.

| Here | What it is |
| --- | --- |
| `anicel_fx/` | The `anicel-fx` command — `check` and `pack` — and `examples/`, eight plugins ([The examples](#the-examples)). Copy an example's folder to start your own. |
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

`check` says `ok` and the first Anicel that reads the plugin
([Versions](#versions)). Under it come what a turn of each loop spends —
what [`anicel_spends`](#pluginwgsl) adds up —, the lines another device may
draw otherwise, and what the plugin asks of a device that some do not give
([Large groups](#large-groups)). Or it says where Anicel would refuse the
shader and why —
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
  effect has room. One that reads farther on some sides may answer a
  `vec4<u32>` instead: past the left, the top, the right and the bottom.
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
| `anicel_in_between(x: f32, y: f32) -> vec4<f32>` | The input at a place between pixels: the four around it mixed, weighed by their alpha. Straight r, g, b, a from 0 to 1. It reads one pixel past the place, which a reach counts. |
| `anicel_row_between(slot: i32, x: f32, y: f32) -> vec4<f32>` | The same of the layer a layer value names. |
| `anicel_value(i: i32, k: i32) -> i32` | Word `k` (0 to 3) of value `i`, in the order of `"params"`. |
| `anicel_float(i: i32, k: i32) -> f32` | The same as a float: a number or an angle as it is, a point's x and y in canvas pixels, a color's r, g, b, a from 0 to 1. |
| `anicel_size() -> vec2<i32>` | The whole picture's size in output pixels. Its places run from (0, 0); a run may draw a part of it. |
| `anicel_out(rgba: u32)` | Writes this invocation's pixel. |
| `anicel_frame()`, `anicel_time()`, `anicel_rate()`, `anicel_scale()` | The frame's number; its time in seconds; the frames a second; the output pixels a canvas pixel — the last three Q.16. |

Things every plugin meets:

- **Values come both ways.** `anicel_value` gives a number, an angle and a
  point in Q.16 (`65536` is one), which holds ±32768 — a value past that
  comes as the end it is past; a color 16 bits a channel — r, g, b, a in words 0 to 3; a checkbox 0 or 1; a menu its
  choice's place; a layer its slot, or -1 where it names none.
  `anicel_float` gives the same as floats, a number whole at any size.
- **What Anicel asks before it draws is integers.** `anicel_reach`,
  `anicel_spends` and all they read hold no float: Anicel asks them on the
  CPU, plans the picture by what they say, and every device is to plan it
  alike.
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
- **A group may share.** `anicel_render`, and the functions it calls, may
  use workgroup memory, `workgroupBarrier` and atomics. Where the groups
  fall on the canvas is the host's to choose, run by run: share to draw
  faster, never to draw otherwise — Shared box blur draws what Box blur
  draws. A barrier must be met by the whole group, and a loop that waits
  at one left by the whole group at once: Anicel refuses what it cannot
  show to be so, because an invocation left waiting would hold the device
  of whoever opens the project.
- **An `override` is what it says it is.** Anicel sets none, so each needs
  its `= …`.
- **The `anicel_` names are the host's**, but `anicel_render`,
  `anicel_reach` and `anicel_spends`.
- **Frames come in any order**, and there is no clock: a frame draws the
  same picture whenever it is asked for. Use `anicel_frame()` and
  `anicel_time()`, as Blink does.

`fx_wgsl/src/check.rs` says the rules in full.

### Alike on every device

Draw with floats as you would anywhere: Anicel works each sum, sine and power
of yours out in one way of its own, so a picture drawn with them is the same
to the last bit on every device. A quotient and a root are the nearest float
there is; a division by a number you write, a sine, a logarithm and the rest
are within a few last places of it, and an `exp`, a `pow`, a `sinh` or a
`cosh` that comes to a very large or a very small one within 80. What is
smaller than a device may keep (2.4e-38) is zero, and what is past the
largest float is the largest: there is no `inf`, no `nan` and no `-0`. One
over zero is the largest, zero over zero is zero, and so is the root of what
is below it.

It stands on one thing no graphics standard promises: that a device rounds a
sum and a product to the nearest float. So Anicel asks each device, once a
run, before it opens a plugin that holds floats, and opens none where the
answer is another: it says so, and draws nothing wrong.

Integers are alike too. Anicel works out their quotients, their remainders and
`countLeadingZeros` itself, and keeps a device's compiler from working a
product out ahead: one maker's driver has some of those wrong.

We ran the tests of all this, every operation held to the last bit, on:

| Device | GPU | Through |
| --- | --- | --- |
| Surface Pro 11 | Intel Arc 140V | Direct3D 12 |
| A Windows PC | NVIDIA GeForce RTX 4080 | Direct3D 12 |
| Galaxy Tab | Qualcomm Adreno 740 | Vulkan |
| A Mac | Apple A18 Pro | Metal |
| iPad Pro | Apple M5 | Metal |

Other makers' chips — AMD's Radeon, Arm's Mali, Samsung's Xclipse,
Imagination's PowerVR — we have not seen yet. Where a picture comes out
otherwise on yours, tell us: open an issue here with the plugin, the device
and the two pictures.

It has its price: a plugin that does little but floats takes two to seven
times as long as it would with the device's own. A sum of integers costs
nothing more, so where a loop runs many times a pixel, as in a blur, add up in
integers and make the sum a float once.

Four things may come out otherwise on another device all the same. None of
them stops a plugin; `anicel-fx check` names every line that holds one.

| | Why | To stay alike |
| --- | --- | --- |
| A sine, a power, a logarithm or the like of numbers alone, in a `const` | It is worked out before the plugin is run, by the maths of the machine it is opened on. | Say `let` in a function instead, or write the number it comes to. |
| Shared memory written past the invocation's own cell | Where two invocations write one cell, the device picks which stays. | Write to the cell your own `local_invocation_index` names, or your `local_invocation_id` for each axis. |
| Shared memory written and read, or written by two kinds of atomics, with no barrier between | The device picks which comes first. | Put a `workgroupBarrier` between: write, wait, read. Shared box blur does. |
| An atomic that swaps (`atomicExchange`), or whose answer you read | The answer is the order the invocations came in. | Add, or take the least, the most, or a bit's and, or, xor, and read the total after a barrier. |

The check is careful: it names what it cannot show to be alike, so a line it
names may be alike all the same.

Arrays you index by a value that changes, kept in a function or in
`var<private>`, are slow on many phones and tablets: a small one read a few
times a pixel can cost more than all the rest. Write the choice out with
`select`, or work the number out.

### Large groups

Every device Anicel runs on gives a group 256 invocations, 256 across or
down, and 16384 bytes of shared memory, of which Anicel keeps 16. You may use
more. `anicel-fx check` says so. A device that gives less does not install
the plugin, and Anicel says what is lacking.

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

#### How a value is shown

A parameter may also say how it is shown. None of these changes what the
shader is given.

| Field | What it says |
| --- | --- |
| `handle` | The mark it is dragged by on the picture ([below](#marks-on-the-picture)). |
| `group` | The `id` of the group it stands in. The description names its groups: `"groups": [{"id": "around", "label": "Around it"}]`. |
| `look` | What it is taken hold of by on its row: `slider`, `value` — its number alone — or `dial`, for an angle. |
| `when` | When it is read: `{"id": "mode", "is": [1, 2]}` — while the menu or checkbox `mode` says one of these: a choice's place, or 0 and 1. At any other time its row is dim. |

Anicel 1.0.2 reads them; an older one shows the same values without them. A
word Anicel cannot read is left out, and the window that installs the plugin
names it — `radius.handle` —, so open your plugin once and see that it names
none.

#### Marks on the picture

A `point` always has its cross. Any other value has the mark its `handle`
names:

| Mark | For | What it is |
| --- | --- | --- |
| `size` | a number, an angle | A square at the end of a length: a width, a radius. |
| `ring` | a number, an angle | A diamond past an edge: how softly it ends, how far beyond it something goes. |
| `arm` | an angle, a number | A disc at the end of a line. An angle turns it, a number is how long it is; one of each makes one arm of both. |
| `lift` | a number, an angle | A pill at the end of a line: a strength, a height. |
| `corner` | a number, an angle | A disc carried round: how many corners there are. |
| `bar` | a number, an angle | A bar: a share of a whole, which has no place of its own. |
| `swatch` | a color | The color: a press opens the color window. |
| `pick` | a color | A color of the picture: carried onto it, it takes the color there. |

The name alone — `"handle": "size"` — puts the mark about the plugin's first
point, or about the middle of the paper where it has none. The second `size`
lies downward where the first lies to the right, and a `ring` stands past
every `size`. To say more, write an object:

```json
{"id": "softness", "kind": "number", "label": "Softness",
 "default": 40, "min": 0, "max": 500,
 "handle": {"mark": "ring", "about": "center", "past": ["radius"], "way": 225}}
```

| Field | What it says |
| --- | --- |
| `mark` | The mark. |
| `about` | What it stands about: the `id` of a point, or of a value with a mark of its own. |
| `way` | Which way it lies from there, in degrees clockwise from straight up. |
| `follows` | The `id` of an angle that turns that way on. |
| `turn` | For an `arm`: the `id` of the angle it carries besides its own value. |
| `past` | The `id`s of the lengths it stands beyond. |
| `rest` | How many pixels further out it begins. |
| `between` | The `id` of a number of corners: it lies halfway between two of them, as the inner corner of a star does. |
| `per`, `of` | How far one of its value is: `per` pixels, or `per` times the paper's width (`"of": "across"`), its height (`down`), its longer side (`longer`) or its shorter (`shorter`). A percent of the width is `"per": 0.01, "of": "across"`. |
| `outline` | What is drawn beside it: `none`, `line`, `ellipse`, `box`, `cell` — a box whose corner the point is — or `star`. |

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
| `ripple` | Drawing with floats: values as they are, a sine, reading between pixels and the picture's size — and a reach that stays in integers. |
| `iris` | The other kinds — a point, a menu, an angle and a checkbox —, marks on the picture and a group, and turning by an angle in integers alone. |
| `blink` | The moment: the frame's number, its time and the frames a second. |
| `shared_blur` | Shared box blur: a group's memory and its barrier. |

## Versions

This is spec 2. An Anicel runs every plugin that uses what it or an older
one brought; what came later, it does not know:

| Since Anicel | |
| --- | --- |
| 1.0.0 | Spec 2 |
| 1.0.1 | `anicel_spends` |
| 1.0.2 | Floats, `anicel_float`, `anicel_in_between`, `anicel_row_between` and `anicel_size` · shared memory written and read as you like, and in functions `anicel_render` calls · every atomic · `override` · a reach for each side · groups past 256 invocations or 16384 bytes |

`anicel-fx` knows this table. `check` says the first Anicel that reads your
plugin, and `pack` writes it in the file, so an Anicel older than that says
which one is needed instead of opening it: 1.0.1 says `The FX plugin
"ripple.anifx" needs Anicel 1.0.2 or later.` Anicel 1.0.0 does not read that
line yet: it refuses the shader, at the first line it does not know. A plugin
that uses none of what came later runs there too.

What a description says of how its values are shown (`handle`, `group`,
`look`, `when`) needs no version: Anicel reads it from 1.0.2 on, and an older
one passes it over.

**Not yet**: subgroups (`enable subgroups`, `subgroupAdd` and the rest). No
Anicel reads them so far; `check` refuses a shader that asks for them, as
Anicel does.

Spec 1's plugins — WebAssembly modules — are not read.
