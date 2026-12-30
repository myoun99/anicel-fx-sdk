use crate::sources::{BESIDE, DISPLACE, ENDLESS, EXAMPLES, FLOAT, GROUP_SUM, HISTOGRAM, MIRROR, ROW_BLUR};
use crate::{Anicel, Asks, Cut, EVERY_DEVICE, Frame, Kernel, PRELUDE, Refusal, Value, open, open_uncut};

const INVERT: &str = crate::sources::INVERT.wgsl;
const BLUR: &str = crate::sources::BLUR.wgsl;
const LAYER: &str = crate::sources::LAYER.wgsl;

/// What a reach is asked: the values and the moment, no picture.
fn ask<'a>(values: &[[i32; 4]], fuel: u32) -> Frame<'a> {
    Frame {
        size: [0, 0],
        out_origin: [0, 0],
        out_size: [0, 0],
        in_origin: [0, 0],
        in_size: [0, 0],
        frame: 0,
        time_q16: 0,
        rate_q16: 24 << 16,
        scale_q16: 1 << 16,
        fuel,
        input: &[],
        rows: &[],
        values: Vec::leak(values.iter().map(|&words| Value { words, ..Value::default() }).collect()),
    }
}

/// What `kernel` answers its reach with, alike on every side.
fn reach_of(kernel: &Kernel, frame: &Frame<'_>) -> Result<u32, Cut> {
    kernel.reach(frame).map(|[left, sides @ ..]| {
        assert_eq!(sides, [left; 3], "one reach for every side");
        left
    })
}

/// A run over `size` at canvas (10, 20), its input `reach` wider.
fn picture<'a>(size: [i32; 2], reach: i32, input: &'a [u32], rows: &'a [u32], values: &[[i32; 4]]) -> Frame<'a> {
    Frame {
        out_origin: [10, 20],
        out_size: size,
        in_origin: [10 - reach, 20 - reach],
        in_size: [size[0] + 2 * reach, size[1] + 2 * reach],
        input,
        rows,
        ..ask(values, 1_000_000)
    }
}

fn opened(plugin: &str) -> Kernel {
    open(plugin).unwrap_or_else(|refusal| panic!("refused: {refusal}"))
}

fn refusal(plugin: &str) -> Refusal {
    match open(plugin) {
        Ok(_) => panic!("opened:\n{plugin}"),
        Err(refusal) => refusal,
    }
}

/// A plugin of `render_body` and `reach_body`, with `extra` before them.
fn plugin(extra: &str, render_body: &str, reach_body: &str) -> String {
    format!(
        "{extra}\n@compute @workgroup_size(16, 16)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {{\n{render_body}\n}}\nfn anicel_reach() -> u32 {{\n{reach_body}\n}}\n"
    )
}

fn pixel(r: u32, g: u32, b: u32, a: u32) -> u32 {
    r | g << 8 | b << 16 | a << 24
}

#[test]
fn the_fixtures_open_and_draw_alike_on_every_device() {
    let fixtures = [
        ("invert", INVERT),
        ("endless", ENDLESS),
        ("blur", BLUR),
        ("layer", LAYER),
        ("row blur", ROW_BLUR),
        ("histogram", HISTOGRAM),
        ("group sum", GROUP_SUM),
        ("mirror", MIRROR),
        ("displace", DISPLACE),
        ("beside", BESIDE),
    ];
    for (name, source) in fixtures {
        let kernel = open(source).unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
        assert_eq!(kernel.differs(), [], "{name}");
        assert!(kernel.needs() <= Anicel(1, 0, 1), "{name}: an older Anicel reads it still");
    }
    let float = opened(FLOAT);
    assert_eq!((float.differs(), float.needs()), (&[][..], Anicel(1, 0, 2)), "a float is answered by the host");
}

/// The lines `source` is told of, each with the first words of why.
fn told(source: &str) -> Vec<(u32, &'static str)> {
    let said = |why: &'static str| {
        ["worked out from numbers alone", "an atomic that swaps", "shared memory written past", "shared memory written and read"]
            .into_iter()
            .find(|start| why.starts_with(start))
            .unwrap_or_else(|| panic!("a why of its own: {why}"))
    };
    opened(source).differs().iter().map(|differs| (differs.line, said(differs.why))).collect()
}

#[test]
fn invert_inverts_every_pixel_of_the_output_alone() {
    let kernel = opened(INVERT);
    let input: Vec<u32> = (0..6).map(|i| pixel(i * 40, 255 - i * 30, i * 7, 100 + i)).collect();
    let mut output = vec![7u32; 6];
    kernel.render(&picture([3, 2], 0, &input, &[], &[]), &mut output).expect("not cut");
    let inverted: Vec<u32> = (0..6).map(|i| pixel(255 - i * 40, i * 30, 255 - i * 7, 100 + i)).collect();
    assert_eq!(output, inverted);
}

#[test]
fn a_pixel_past_the_output_is_written_by_no_invocation() {
    // Seventeen wide: the second group's fifteen spare columns run too, and
    // write nothing — the output is exactly the plane.
    let kernel = opened(INVERT);
    let input = vec![pixel(1, 2, 3, 4); 17];
    let mut output = vec![0u32; 17];
    kernel.render(&picture([17, 1], 0, &input, &[], &[]), &mut output).expect("not cut");
    assert_eq!(output, vec![pixel(254, 253, 252, 4); 17]);
}

#[test]
fn the_blur_answers_its_reach_from_its_value() {
    let kernel = opened(BLUR);
    assert_eq!(reach_of(&kernel, &ask(&[[3 << 16, 0, 0, 0]], 1_000_000)), Ok(3));
    assert_eq!(reach_of(&kernel, &ask(&[[100 << 16, 0, 0, 0]], 1_000_000)), Ok(64), "clamped");
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000_000)), Ok(0), "a value past the declared ones is 0");
    // In output pixels, as the SDK's README teaches (fx-plugin-sdk-fixes-
    // before-release, 검증 12-09: the example read canvas pixels as output).
    let reach = |scale_q16: i32, radius: i32| {
        let values = [[radius, 0, 0, 0]];
        reach_of(&kernel, &Frame { scale_q16, ..ask(&values, 1_000_000) })
    };
    assert_eq!(reach(2 << 16, 3 << 16), Ok(6), "twice the canvas's at twice its scale");
    assert_eq!(reach(1 << 15, 3 << 16), Ok(1), "half of 3, cut to whole pixels");
    assert_eq!(reach(4 << 16, 40 << 16), Ok(64), "clamped in output pixels");
    assert_eq!(reach(1 << 16, 3 << 16 | 0xffff), Ok(3), "at scale 1 as before: cut, not rounded");
}

#[test]
fn the_blur_averages_what_its_reach_brings_in() {
    let kernel = opened(BLUR);
    let (size, reach) = ([4, 3], 1);
    let (width, height) = (size[0] + 2 * reach, size[1] + 2 * reach);
    let input: Vec<u32> = (0..width * height).map(|i| pixel((i * 37 % 256) as u32, (i * 11 % 256) as u32, 9, 255)).collect();
    let mut output = vec![0u32; (size[0] * size[1]) as usize];
    let values = [[1 << 16, 0, 0, 0]];
    kernel.render(&picture(size, reach, &input, &[], &values), &mut output).expect("not cut");
    for y in 0..size[1] {
        for x in 0..size[0] {
            let mut sum = [0u32; 4];
            for dy in 0..3 {
                for dx in 0..3 {
                    let word = input[((y + dy) * width + x + dx) as usize];
                    for (channel, total) in sum.iter_mut().enumerate() {
                        *total += (word >> (8 * channel)) & 0xff;
                    }
                }
            }
            let mean = sum.map(|total| (total + 4) / 9);
            assert_eq!(output[(y * size[0] + x) as usize], pixel(mean[0], mean[1], mean[2], mean[3]), "({x}, {y})");
        }
    }
}

#[test]
fn the_layer_reader_reads_the_slot_its_value_names() {
    let kernel = opened(LAYER);
    let input = [pixel(9, 9, 9, 255), 0];
    let rows = [pixel(1, 1, 1, 1), pixel(2, 2, 2, 2), pixel(3, 3, 3, 3), pixel(4, 4, 4, 4)];
    let mut output = [0u32; 2];
    kernel.render(&picture([2, 1], 0, &input, &rows, &[[1, 0, 0, 0]]), &mut output).expect("not cut");
    assert_eq!(output, [pixel(9, 9, 9, 255), pixel(4, 4, 4, 4)], "slot 1's second pixel behind the hole");
    kernel.render(&picture([2, 1], 0, &input, &rows, &[[-1, 0, 0, 0]]), &mut output).expect("not cut");
    assert_eq!(output, [pixel(9, 9, 9, 255), 0], "slot -1 names no layer: transparent");
}

#[test]
fn the_endless_plugin_is_cut_in_its_reach_and_its_render() {
    let kernel = opened(ENDLESS);
    assert_eq!(reach_of(&kernel, &ask(&[], 10_000)), Err(Cut));
    let input = [0u32; 4];
    let mut output = [0u32; 4];
    let frame = Frame { fuel: 10_000, ..picture([2, 2], 0, &input, &[], &[]) };
    assert_eq!(kernel.render(&frame, &mut output), Err(Cut));
}

/// The cost one turn of the counted text's first charge names.
fn first_turn(kernel: &Kernel) -> u32 {
    let turn = kernel.loops().first().expect("a loop").turn;
    let source = kernel.source();
    assert!(source.contains(&format!("anicel_host_spend({turn}u)")), "the charge it writes:\n{source}");
    turn as u32
}

#[test]
fn a_plugin_is_cut_at_the_one_turn_its_share_runs_out_at() {
    // Ten turns cost ten charges: a share of exactly that ends the loop
    // whole, one less cuts it — the same place on every device, since the
    // cost is read from the source.
    let kernel = opened(&plugin("", "", "var n = 0u;\nfor (var i = 0u; i < 10u; i++) { n += 1u; }\nreturn n;"));
    let turn = first_turn(&kernel);
    assert!(turn > 1, "a turn costs its size, not one: {turn}");
    assert_eq!(reach_of(&kernel, &ask(&[], 10 * turn)), Ok(10));
    assert_eq!(reach_of(&kernel, &ask(&[], 10 * turn - 1)), Err(Cut));
}

#[test]
fn a_kernel_says_each_loops_turn_in_the_order_they_are_written() {
    // A helper's loop, the render's and the reach's — each a size of its
    // own, so the order shows.
    let kernel = opened(&plugin(
        "fn helper(x: u32) -> u32 { var n = x; loop { n += 1u; if n > 9u { break; } } return n; }",
        "var k = 0u;\nfor (var i = 0u; i < 3u; i++) { k += i * 3u + 1u; k ^= i; k = k * 5u + i; }\nanicel_out(k);",
        "var n = 0u;\nwhile n < 2u { n += 1u; }\nreturn helper(n);",
    ));
    let loops = kernel.loops();
    let lines: Vec<_> = loops.iter().map(|l| l.line).collect();
    assert_eq!(lines, [1, 5, 10], "the line each is written on: {loops:?}");
    let source = kernel.source();
    let mut after = 0;
    for turn in loops.iter().map(|l| l.turn) {
        let at = source[after..].find(&format!("anicel_host_spend({turn}u)")).unwrap_or_else(|| {
            panic!("{turn} after byte {after}:\n{source}");
        });
        after += at + 1;
    }
}

/// A render of ten turns that says its pixels spend what value 0 holds.
fn ten_turns_saying(spends_body: &str) -> String {
    let render = "var n = 0u;\nfor (var i = 0u; i < 10u; i++) { n += 1u; }\nanicel_out(n);";
    format!("{}fn anicel_spends() -> u32 {{\n{spends_body}\n}}\n", plugin("", render, "return 0u;"))
}

#[test]
fn a_pixel_is_held_to_what_its_plugin_says_it_spends() {
    let kernel = opened(&ten_turns_saying("return u32(anicel_value(0, 0));"));
    let ten = 10 * kernel.loops()[0].turn as u32;
    let drawn = |kernel: &Kernel, says: u32, fuel: u32| {
        let values = [[says as i32, 0, 0, 0]];
        let mut output = [0u32; 1];
        let frame = Frame { fuel, ..picture([1, 1], 0, &[0], &[], &values) };
        let held = kernel.held(&frame).map(|held| held.fuel);
        (held, kernel.render(&frame, &mut output).map(|()| output[0]))
    };
    assert_eq!(drawn(&kernel, ten, 1_000_000), (Ok(ten), Ok(10)), "what it says is enough");
    assert_eq!(drawn(&kernel, ten - 1, 1_000_000), (Ok(ten - 1), Err(Cut)), "it spends one more than it says");
    assert_eq!(drawn(&kernel, 1_000_000, ten - 1), (Ok(ten - 1), Err(Cut)), "the share holds where it is less");
    assert_eq!(drawn(&kernel, 0, 1_000_000), (Ok(0), Err(Cut)), "nothing is a spend too");
    let uncut = open_uncut(&ten_turns_saying("return u32(anicel_value(0, 0));")).expect("opened");
    assert_eq!(drawn(&uncut, 1, ten), (Ok(ten), Ok(10)), "nothing cuts an uncut one at what it says");
    let silent = opened(&plugin("", "anicel_out(1u);", "return 0u;"));
    assert_eq!(drawn(&silent, 5, 77), (Ok(77), Ok(1)), "one that says nothing has the share");
}

#[test]
fn a_spend_is_asked_before_any_picture_and_is_cut_as_a_reach_is() {
    // It reads a pixel inside the input and one of a layer's: clear both,
    // whatever the run's pictures hold — and wherever a device holds them.
    let kernel = opened(&ten_turns_saying("return 500u + anicel_in(10, 20) + anicel_row(0, 10, 20);"));
    let (input, rows) = ([7u32; 1], [9u32; 1]);
    let frame = picture([1, 1], 0, &input, &rows, &[]);
    assert_eq!(kernel.held(&frame).map(|held| held.fuel), Ok(500));
    let on_the_device = Frame { input: &[], rows: &[], ..frame };
    assert_eq!(kernel.held(&on_the_device).map(|held| held.fuel), Ok(500));
    let held = kernel.held(&frame).expect("not cut");
    assert_eq!((held.in_size, held.input, held.rows), (frame.in_size, frame.input, frame.rows), "the run's own go on");
    let endless = opened(&ten_turns_saying("var n = 0u;\nloop { n += 1u; if n == 0u { break; } }\nreturn n;"));
    assert_eq!(endless.held(&frame).map(|held| held.fuel), Err(Cut));
    assert_eq!(endless.render(&frame, &mut [0]), Err(Cut), "a run of it is a run cut");
}

#[test]
fn a_plugin_without_a_loop_runs_its_straight_code_whatever_its_share() {
    let straight = opened(INVERT).most(0);
    assert!((20..500).contains(&straight), "Invert's straight code: {straight}");
    assert_eq!(opened(INVERT).most(u32::MAX), straight);
    for example in EXAMPLES {
        let kernel = opened(example.wgsl);
        let loops = !kernel.loops().is_empty();
        assert_eq!(kernel.most(1000) - kernel.most(0), if loops { 1000 } else { 0 }, "{}", example.name);
    }
    assert_eq!(opened(BLUR).most(u32::MAX), u32::MAX, "held at the most it can say");
}

#[test]
fn only_a_loop_the_render_comes_to_spends_its_share() {
    let looping = "fn looping(x: u32) -> u32 { var n = x; loop { n += 1u; if n > 9u { break; } } return n; }\n";
    let between = format!("{looping}fn between(x: u32) -> u32 {{ return looping(x) + 1u; }}");
    let spends = |source: &str| opened(source).most(1000) != opened(source).most(0);
    assert!(spends(&plugin(&between, "anicel_out(between(at.x));", "return 0u;")), "through what it calls calls");
    assert!(spends(&plugin(&between, "if at.x > 3u { anicel_out(looping(at.x)); }", "return 0u;")), "on one side of an if");
    assert!(!spends(&plugin(&between, "anicel_out(at.x);", "return between(0u);")), "the reach's alone");
}

#[test]
fn straight_code_is_every_helper_as_often_as_it_is_called() {
    // Each helper calls the one before it twice: twice the code a step.
    let doubling = |steps: usize| {
        let mut helpers = "fn h0(x: u32) -> u32 { return x + 1u; }\n".to_string();
        for step in 1..=steps {
            let of = step - 1;
            helpers.push_str(&format!("fn h{step}(x: u32) -> u32 {{ return h{of}(x) ^ h{of}(x + 1u); }}\n"));
        }
        opened(&plugin(&helpers, &format!("anicel_out(h{steps}(at.x));"), "return 0u;")).most(0)
    };
    let (ten, eleven) = (doubling(10), doubling(11));
    assert!(ten > 1 << 10 && eleven > 2 * ten - 100, "{ten} then {eleven}");
    assert_eq!(doubling(70), u32::MAX, "past what a size can hold");
}

#[test]
fn the_examples_that_loop_say_about_twice_what_they_spend() {
    for (name, source) in [("blur", BLUR), ("shared blur", SHARED_BLUR)] {
        let kernel = opened(source);
        let [outer, inner] = kernel.loops() else { panic!("{name}'s two loops") };
        for radius in [0u64, 1, 4, 16, 64] {
            let side = 2 * radius + 1;
            let spent = (side * (outer.turn + side * inner.turn)) as u32;
            let values = [[(radius as i32) << 16, 0, 0, 0]];
            let says = kernel.held(&ask(&values, u32::MAX)).expect("not cut").fuel;
            assert!(says >= spent / 2 * 3 && says <= spent * 3, "{name} at {radius}: says {says}, spends {spent}");
            if radius > 4 {
                continue;
            }
            let draws = |fuel: u32| kernel.render(&Frame { fuel, ..picture([1, 1], 0, &[0], &[], &values) }, &mut [0]);
            assert_eq!((draws(spent), draws(spent - 1)), (Ok(()), Err(Cut)), "{name} at {radius} spends {spent}");
        }
    }
}

#[test]
fn every_loop_of_the_plugins_pays_and_the_render_enters_first() {
    let kernel = opened(BLUR);
    let source = kernel.source();
    let plugin_part = &source[..source.len() - PRELUDE.len()];
    assert_eq!(plugin_part.matches("anicel_host_spend(").count(), 2, "the blur's two loops:\n{plugin_part}");
    assert!(
        plugin_part.contains(
            "fn anicel_render(@builtin(global_invocation_id) anicel_host_raw_at: vec3<u32>) { let at = \
             anicel_host_raw_at + vec3<u32>(anicel_host_frame.chunk * vec2<u32>(16u, 16u), 0u); \
             anicel_host_enter(at);"
        ),
        "{plugin_part}"
    );
}

#[test]
fn a_render_reads_its_ids_as_the_whole_run_has_them_in_any_chunk() {
    // The device dispatches a run in chunks, each its first group in the
    // frame: the ids the plugin reads are the undivided run's.
    let ids = "@compute @workgroup_size(4, 2)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>, \
               @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {\n\
               anicel_out(at.x | (at.y << 8u) | (group.x << 16u) | (group.y << 20u) | (groups.x << 24u) | (groups.y << 28u));\n}\n\
               fn anicel_reach() -> u32 { return 0u; }";
    let kernel = opened(ids);
    let source = kernel.source();
    for (name, taken) in [
        ("at", "anicel_host_raw_at + vec3<u32>(anicel_host_frame.chunk * vec2<u32>(4u, 2u), 0u)"),
        ("group", "anicel_host_raw_group + vec3<u32>(anicel_host_frame.chunk, 0u)"),
        ("groups", "vec3<u32>((vec2<u32>(anicel_host_frame.out_size) + vec2<u32>(3u, 1u)) / vec2<u32>(4u, 2u), 1u)"),
    ] {
        assert!(source.contains(&format!("anicel_host_raw_{name}: vec3<u32>")), "{name} renamed:\n{source}");
        assert!(source.contains(&format!("let {name} = {taken};")), "{name} taken again:\n{source}");
    }
    // Undivided, on the CPU: each pixel its own place, its group and the
    // run's groups — 10 × 5 is 3 groups across and 3 down.
    let input = vec![0u32; 50];
    let frame = Frame { fuel: 10_000, ..picture([10, 5], 0, &input, &[], &[]) };
    let mut output = vec![0u32; 50];
    assert_eq!(kernel.render(&frame, &mut output), Ok(()));
    for (at, &word) in output.iter().enumerate() {
        let (x, y) = (at as u32 % 10, at as u32 / 10);
        assert_eq!(word, x | y << 8 | (x / 4) << 16 | (y / 2) << 20 | 3 << 24 | 3 << 28, "at ({x}, {y})");
    }
}

#[test]
fn a_shift_takes_its_amount_mod_32_as_wgsl_has_it() {
    // naga's SPIR-V and MSL writers hand an amount of 32 or more on as it
    // is; WGSL takes it mod 32, and so does every device then. An amount
    // written by name — a `let`, a `var`, an argument — is taken where it
    // is used: the `let` keeps its value for its other uses.
    let shifts = "fn by_argument(n: u32) -> u32 { return 1u << (n); }\n\
                  @compute @workgroup_size(16, 16)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {\n\
                  let by = vec2<u32>(33u, 40u) + at.xy;\n\
                  anicel_out((1u << by.x) | (0x80000000u >> (by.y >> (at.x + 1u))) | (vec2<u32>(2u) << by).y);\n}\n\
                  fn anicel_reach() -> u32 {\n\
                  var by = 35u; let far = 34u + by; var v = 1u << by; v <<= far; v |= by_argument(far);\n\
                  return v + far * 1000u;\n}";
    let kernel = opened(shifts);
    let source = kernel.source();
    let plugin_part = &source[..source.len() - PRELUDE.len()];
    assert_eq!(plugin_part.matches(") % 32u)").count(), 7, "every amount it shifts by, nested ones too:\n{plugin_part}");
    assert!(plugin_part.contains("1u << ((by.x) % 32u)"), "{plugin_part}");
    assert!(plugin_part.contains("vec2<u32>(2u) << ((by) % 32u)"), "a vector's amount, by name:\n{plugin_part}");
    assert!(plugin_part.contains("let by = vec2<u32>(33u, 40u) + at.xy;"), "a let as it is written:\n{plugin_part}");
    assert!(plugin_part.contains("1u << (((n) % 32u))"), "an argument, where it is used:\n{plugin_part}");
    // 1 << 35 is 8; 8 << 69 is 256; 1 << 69 is 32; far is 69 still.
    assert_eq!(reach_of(&kernel, &picture([1, 1], 0, &[0], &[], &[])), Ok(256 + 32 + 69_000));
}

#[test]
fn a_product_shifted_down_is_kept_whole() {
    // A Galaxy Tab's GPU shifts the number and not the product, unless the
    // product is a sum: the host's zero makes it one.
    let source = "const five = 5u;\n\
                  fn anicel_reach() -> u32 {\n\
                  let x = u32(anicel_value(0, 0));\n\
                  let p = 7u * x;\n\
                  let q = i32(x) * -9;\n\
                  let v = (vec2<u32>(x, x + 1u) * vec2<u32>(3u, 5u)) >> vec2<u32>(1u);\n\
                  return ((five * x) >> 1u) + (p >> 2u) + (p >> 3u) + u32(q >> 1u) + (u32(i32(x) * 11) >> 3u) + v.x + v.y\n\
                  + ((x * 3u * x) >> 1u) + (((5u * x) >> 1u) >> (x & 1u));\n}\n\
                  @compute @workgroup_size(8, 8)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) { anicel_out((3u * at.x) >> 1u); }\n";
    let kernel = opened(source);
    for kept in [
        "five * x + anicel_host_frame.spare)",
        // Shifted twice, and kept once.
        "let p = 7u * x + anicel_host_frame.spare;",
        "let q = i32(x) * -9 + i32(anicel_host_frame.spare);",
        "vec2<u32>(3u, 5u) + anicel_host_frame.spare)",
        "u32(i32(x) * 11 + i32(anicel_host_frame.spare))",
        "x * 3u * x + anicel_host_frame.spare)",
        "((5u * x + anicel_host_frame.spare) >>",
        "3u * at.x + anicel_host_frame.spare)",
    ] {
        assert!(kernel.source().contains(kept), "{kept}:\n{}", kernel.source().split("// ── ").next().unwrap());
    }
    let x = 1237u32;
    let parts = [
        (5 * x) >> 1,
        (7 * x) >> 2,
        (7 * x) >> 3,
        ((x as i32 * -9) >> 1) as u32,
        (x * 11) >> 3,
        (3 * x) >> 1,
        (5 * (x + 1)) >> 1,
        (x * 3 * x) >> 1,
        ((5 * x) >> 1) >> (x & 1),
    ];
    let wgsl = parts.into_iter().fold(0, u32::wrapping_add);
    assert_eq!(reach_of(&kernel, &ask(&[[x as i32, 0, 0, 0]], 1_000)), Ok(wgsl));
    let left = opened(&plugin("", "anicel_out(((3u * at.x + 1u) >> 1u) + ((at.x * at.y) >> 1u) + ((3u * at.x) << 1u));", "return 0u;"));
    assert!(!left.source().split("// ── ").next().unwrap().contains("spare"), "a sum, a product of no number, a shift up");
}

#[test]
fn a_call_in_a_loop_costs_what_it_calls() {
    // The same loop, calling a helper of one statement or of ten: only the
    // callee's straight size tells the two turns apart.
    let turn_with = |helper_body: &str| {
        first_turn(&opened(&plugin(
            &format!("fn helper(x: u32) -> u32 {{ {helper_body} }}"),
            "",
            "var n = 0u;\nloop { n += helper(n) & 1u; n += 1u; if n > 3u { break; } }\nreturn n;",
        )))
    };
    let small = turn_with("return x;");
    let big = turn_with("let a = x * 3u; let b = a + 7u; let c = b ^ a; let d = c * c; return d + b;");
    assert!(big >= small + 8, "the callee's straight size is in the turn: {small} -> {big}");
}

#[test]
fn braces_in_comments_do_not_move_a_charge() {
    let kernel = opened(&plugin(
        "",
        "",
        "var n = 0u;\nfor (var i = 0u; i < 3u; i++) /* { */ // {\n{ n += 1u; }\nreturn n;",
    ));
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000_000)), Ok(3));
    assert!(kernel.source().contains("// {\n{ if anicel_host_spend("), "{}", kernel.source());
}

#[test]
fn a_builtin_over_four_bytes_is_called_through_the_prelude() {
    // count.rs's 🔧: every device compiles the same 32-bit shifts for them.
    let kernel = opened(&plugin(
        "fn mine(v: vec4<u32>) -> u32 { return 1u ^ pack4xU8(v); }",
        "let v = vec4<u32>(at.xy, 300u, 4u);\n\
         let w = mine(v) ^ pack4xU8Clamp(v) ^ pack4xI8(vec4<i32>(v)) ^ pack4xI8Clamp(vec4<i32>(v));\n\
         anicel_out(w ^ unpack4xU8(w).x ^ u32(unpack4xI8(w).y) ^ dot4U8Packed(w, w) ^ u32(dot4I8Packed(w, w)));",
        "return 7u ^ pack4xU8(vec4<u32>(u32(anicel_value(0, 0))) >> vec4<u32>(0u, 8u, 16u, 24u));",
    ));
    let plugin_part = kernel.source().split(PRELUDE).next().expect("the plugin comes first");
    for called in [
        "anicel_host_pack4xU8(v)",
        "anicel_host_pack4xU8Clamp(v)",
        "anicel_host_pack4xU8(vec4",
        "anicel_host_pack4xI8(vec4",
        "anicel_host_pack4xI8Clamp(vec4",
        "anicel_host_unpack4xU8(w)",
        "anicel_host_unpack4xI8(w)",
        "anicel_host_dot4U8Packed(w, w)",
        "anicel_host_dot4I8Packed(w, w)",
    ] {
        assert_eq!(plugin_part.matches(called).count(), 1, "{called}:\n{plugin_part}");
    }
    assert_eq!(reach_of(&kernel, &ask(&[[0x0403_0201, 0, 0, 0]], 1_000)), Ok(7 ^ 0x0403_0201));
}

#[test]
fn a_builtin_over_four_bytes_gives_what_wgsl_says() {
    // The prelude's shifts (count.rs's 🔧), held to WGSL's own definition
    // of each — the words known only as it runs, so nothing is folded.
    let word = |k: u32| format!("u32(anicel_value(0, {k}))");
    let ints = "vec4<i32>(anicel_value(0, 0), anicel_value(0, 1), anicel_value(0, 2), anicel_value(0, 3))";
    let bytes = 0x80FF_7F01_u32 as i32; // 0x01, 0x7F, 0xFF, 0x80, lowest first
    let cases: [(String, [i32; 4], u32); 8] = [
        (
            format!("let u = unpack4xU8({});\nreturn u.x + u.y * 3u + u.z * 7u + u.w * 11u;", word(0)),
            [bytes, 0, 0, 0],
            1 + 127 * 3 + 255 * 7 + 128 * 11,
        ),
        (
            format!("let i = unpack4xI8({});\nreturn u32(i.x + i.y * 3 + i.z * 7 + i.w * 11 + 10000);", word(0)),
            [bytes, 0, 0, 0],
            (1 + 127 * 3 - 7 - 128 * 11 + 10000) as u32,
        ),
        (format!("return pack4xU8(vec4<u32>({ints}));"), [0x101, 2, 0x3FF, 4], 0x04FF_0201),
        (format!("return pack4xU8Clamp(vec4<u32>({ints}));"), [0x101, 2, 0x3FF, 4], 0x04FF_02FF),
        (format!("return pack4xI8({ints});"), [-1, 127, -300, 5], 0x05D4_7FFF),
        (format!("return pack4xI8Clamp({ints});"), [-1, 127, -300, 300], 0x7F80_7FFF),
        (
            format!("return dot4U8Packed({}, {});", word(0), word(1)),
            [bytes, 0x0102_0304, 0, 0],
            4 + 127 * 3 + 255 * 2 + 128,
        ),
        (
            format!("return u32(dot4I8Packed({}, {}));", word(0), word(1)),
            [bytes, 0xFF02_0304_u32 as i32, 0, 0],
            4 + 127 * 3 - 2 + 128,
        ),
    ];
    for (reach, words, wgsl) in cases {
        let kernel = opened(&plugin("", "anicel_out(0u);", &reach));
        assert_eq!(reach_of(&kernel, &ask(&[words], 1_000)), Ok(wgsl), "{reach}");
    }
}

#[test]
fn the_integers_are_wgsls() {
    // value 0's words are 0, -1, i32::MIN, 33 — known only at run time.
    let kernel = opened(&plugin(
        "",
        "",
        "let zero = anicel_value(0, 0);\nlet minus = anicel_value(0, 1);\nlet low = anicel_value(0, 2);\nlet far = u32(anicel_value(0, 3));\n\
         var table = array<u32, 3>(5u, 6u, 7u);\n\
         let a = (7 / zero == 7) && (7 % zero == 0) && (low / minus == low) && (low % minus == 0);\n\
         let b = (1u << far) == 2u && (-8 >> far) == -4;\n\
         let c = table[u32(minus)] == 7u && table[far] == 7u;\n\
         let d = (low + minus) == 2147483647 && abs(low) == low;\n\
         return u32(a) | u32(b) << 1u | u32(c) << 2u | u32(d) << 3u;",
    ));
    let values = [[0, -1, i32::MIN, 33]];
    assert_eq!(reach_of(&kernel, &ask(&values, 1_000_000)), Ok(0b1111));
}

#[test]
fn the_frame_crosses_member_by_member() {
    // frame.rs's `words` lays the prelude's AnicelFrame out by place, a
    // word a scalar, and both runs read a binding's words in that order:
    // no member may sit past a gap.
    let module = naga::front::wgsl::parse_str(PRELUDE).expect("the prelude parses alone");
    let frame = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("AnicelFrame")).expect("the struct");
    let naga::TypeInner::Struct { ref members, span } = frame.1.inner else { panic!("a struct") };
    let names: Vec<_> = members.iter().map(|m| m.name.as_deref().unwrap_or("")).collect();
    assert_eq!(
        names,
        [
            "out_origin", "out_size", "in_origin", "in_size", "rows", "values", "frame", "time_q16", "rate_q16",
            "scale_q16", "fuel", "spare", "chunk", "size",
        ]
    );
    let offsets: Vec<_> = members.iter().map(|m| m.offset).collect();
    assert_eq!(offsets, [0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72]);
    assert_eq!(span, 80);
}

#[test]
fn a_frame_binds_its_words_as_the_prelude_reads_them() {
    let input = [7u32, 8, 9, 10, 11, 12];
    let rows = [1u32; 12];
    let values = [
        Value { words: [1, -2, 3, i32::MIN], floats: [0.5, -0.0, 1e30, 1.0] },
        Value { words: [5, 6, 7, 8], floats: [70000.25, 0.0, 0.0, 0.0] },
    ];
    let frame = Frame {
        size: [14, 15],
        out_origin: [-3, 4],
        out_size: [5, 6],
        in_origin: [-7, 8],
        in_size: [3, 2],
        frame: 9,
        time_q16: -10,
        rate_q16: 11,
        scale_q16: 12,
        fuel: 13,
        input: &input,
        rows: &rows,
        values: &values,
    };
    let output = [42u32; 3];
    let word = |name: &str| frame.bound(name, &output).expect(name).into_owned();
    let signed = |words: &[i32]| words.iter().map(|&w| w as u32).collect::<Vec<_>>();
    assert_eq!(word("anicel_host_frame"), signed(&[-3, 4, 5, 6, -7, 8, 3, 2, 2, 2, 9, -10, 11, 12, 13, 0, 0, 0, 14, 15]));
    assert_eq!(word("anicel_host_input"), input);
    assert_eq!(word("anicel_host_rows"), rows);
    let floats = [0.5f32, -0.0, 1e30, 1.0, 70000.25, 0.0, 0.0, 0.0].map(f32::to_bits);
    assert_eq!(word("anicel_host_values"), [signed(&[1, -2, 3, i32::MIN, 5, 6, 7, 8]), floats.to_vec()].concat());
    assert_eq!(word(crate::OUTPUT), output);
    assert_eq!(word(crate::TOLD), [0; crate::TOLD_WORDS], "not cut, and having read nothing");
    assert_eq!(frame.bound("anicel_host_fuel", &output), None, "a private is not bound");
}

#[test]
fn a_kernel_names_the_bindings_its_render_reaches() {
    let bindings = |source: &str| -> Vec<(u32, String, bool, bool)> {
        let kernel = open(source).expect("opens");
        kernel.bindings().iter().map(|b| (b.number, b.name.to_string(), b.uniform, b.written)).collect()
    };
    let frame = (0, "anicel_host_frame".to_string(), true, false);
    let input = (1, "anicel_host_input".to_string(), false, false);
    let output = (2, "anicel_host_output".to_string(), false, true);
    let values = (3, "anicel_host_values".to_string(), false, false);
    let rows = (4, "anicel_host_rows".to_string(), false, false);
    let told = (5, "anicel_host_told".to_string(), false, true);
    // Every render reads the cut as it enters (prelude `anicel_host_enter`).
    assert_eq!(bindings(INVERT), [frame.clone(), input.clone(), output.clone(), told.clone()]);
    assert_eq!(bindings(BLUR), [frame.clone(), input.clone(), output.clone(), values.clone(), told.clone()]);
    assert_eq!(bindings(LAYER), [frame, input, output, values, rows, told]);
}

#[test]
fn the_told_crosses_member_by_member() {
    // frame.rs's TOLD_WORDS, a word a member, in the order both runs read.
    let module = naga::front::wgsl::parse_str(PRELUDE).expect("the prelude parses alone");
    let told = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("AnicelTold")).expect("the struct");
    let naga::TypeInner::Struct { ref members, span } = told.1.inner else { panic!("a struct") };
    let names: Vec<_> = members.iter().map(|m| m.name.as_deref().unwrap_or("")).collect();
    assert_eq!(names, ["cut", "far"]);
    assert_eq!(span, 4 * crate::TOLD_WORDS as u32);
}

#[test]
fn a_run_tells_the_farthest_it_asked_a_picture_for() {
    // Across or down, whichever is more, from the pixel that asked — the
    // output is canvas x 10 to 14 and y 20 to 22, and an invocation of its
    // groups past it asks too —, wherever the place lies and for a slot
    // that names no layer: what is asked, not what is found.
    let size = [5, 3];
    let input = canvas(size, |i| i * 0x0102_0304);
    let rows = canvas([size[0], 2 * size[1]], |i| i ^ 0x8000_0000);
    let far = |source: &str, values: &[[i32; 4]]| {
        let mut output = vec![0; 15];
        opened(source).render_far(&picture(size, 0, &input, &rows, values), &mut output).expect("not cut")
    };
    let reading = |body: &str| plugin("", &format!("let here = anicel_here();\n{body}"), "return 0u;");
    assert_eq!(far(INVERT, &[]), 0, "its own pixel");
    assert_eq!(far(BLUR, &[[3 << 16, 0, 0, 0]]), 3, "the blur's radius");
    assert_eq!(far(LAYER, &[[1, 0, 0, 0]]), 0, "its own pixel of a layer");
    assert_eq!(far(MIRROR, &[[30, 0, 0, 0]]), 40, "x 10 reads x 50");
    assert_eq!(far(BESIDE, &[[13, 0, 0, 0], [0, 0, 0, 0], [7, 0, 0, 0]]), 7, "a layer, on one side");
    assert_eq!(far(BESIDE, &[[13, 0, 0, 0], [-1, 0, 0, 0], [7, 0, 0, 0]]), 7, "a slot naming no layer");
    assert_eq!(far(BESIDE, &[[10, 0, 0, 0], [0, 0, 0, 0], [7, 0, 0, 0]]), 0, "no pixel on that side");
    assert_eq!(far(&reading("anicel_out(anicel_in(here.x, here.y + 9));"), &[]), 9, "down");
    assert_eq!(far(&reading("anicel_out(anicel_row(0, here.x - 6, here.y));"), &[]), 6, "a layer, across");
    assert_eq!(far(&reading("anicel_out(7u);"), &[]), 0, "nothing asked");
    let most = far(&reading("anicel_out(anicel_in(-2147483647 - 1, here.y));"), &[]);
    assert_eq!(most, (1 << 31) + 25, "from x 25, the last of a group 16 across, to the least i32, counted whole");
}

#[test]
fn a_plugin_shares_its_group_where_it_keeps_memory_there() {
    let barrier = plugin("", "workgroupBarrier();\nanicel_out(0u);", "return 0u;");
    let plugins = [
        ("invert", INVERT, false),
        ("blur", BLUR, false),
        ("layer", LAYER, false),
        ("mirror", MIRROR, false),
        ("displace", DISPLACE, false),
        ("beside", BESIDE, false),
        ("a barrier alone", &barrier, false),
        ("row blur", ROW_BLUR, true),
        ("histogram", HISTOGRAM, true),
        ("group sum", GROUP_SUM, true),
    ];
    for (name, source, shares) in plugins {
        assert_eq!(opened(source).shares_a_group(), shares, "{name}");
    }
}

#[test]
fn what_the_check_refuses_and_why() {
    let render = "anicel_out(0u);";
    let reach = "return 0u;";
    let with_render_argument = |argument: &str| {
        plugin("", render, reach).replace("at: vec3<u32>) {", &format!("at: vec3<u32>, {argument}) {{"))
    };
    let spends = |function: &str| format!("{}{function}", plugin("", render, reach));
    let cases: [(&str, String, &str); 26] = [
        ("a spend of i32", spends("fn anicel_spends() -> i32 { return 1; }"), "says what a pixel spends"),
        ("a spend for each side", spends("fn anicel_spends() -> vec4<u32> { return vec4<u32>(); }"), "says what a pixel spends"),
        ("a spend of something", spends("fn anicel_spends(x: u32) -> u32 { return x; }"), "says what a pixel spends"),
        ("a spend that is no function", plugin("const anicel_spends = 5u;", render, reach), "names are the host's"),
        ("a float literal asked", plugin("", render, "let x = 1.5;\nreturn 0u;"), "no float in what"),
        ("a float conversion asked", plugin("", render, "return u32(f32(3));"), "`f32` — no float in what"),
        ("a float value asked", plugin("", render, "return u32(anicel_float(0, 0));"), "no float in what"),
        ("a float a helper of the reach's makes", plugin("fn far() -> u32 { return u32(anicel_float(0, 0)); }", render, "return far();"), "no float in what"),
        ("a float in what the reach names", plugin("const HALF = 0.5;\nconst FAR = u32(HALF * 8);", render, "return FAR;"), "no float in what"),
        ("a float in a spend", spends("fn anicel_spends() -> u32 { return u32(sqrt(4)); }"), "`sqrt` — no float in what"),
        ("a texture", plugin("@group(1) @binding(0) var picture: texture_2d<u32>;", render, reach), "no texture"),
        ("its own binding", plugin("@group(1) @binding(0) var<storage> extra: array<u32>;", render, reach), "binds nothing"),
        ("shared memory asked", plugin("var<workgroup> tile: array<u32, 256>;", render, "return tile[0];"), "with no group"),
        ("a barrier asked", plugin("fn wait() { workgroupBarrier(); }", "wait();", "wait();\nreturn 0u;"), "with no group"),
        ("an anicel_ name", plugin("fn anicel_mine() -> u32 { return 1u; }", render, reach), "names are the host's"),
        ("the host's spend", plugin("", "let paid = anicel_host_spend(1u);", reach), "`anicel_host_spend` is the host's"),
        ("the host's fuel", plugin("", "anicel_host_fuel = 99u;", reach), "`anicel_host_fuel` is the host's"),
        ("the host's output", plugin("", "anicel_host_output[0] = 1u;", reach), "`anicel_host_output` is the host's"),
        ("an override that says nothing", plugin("override strength: u32;", render, reach), "says what it is"),
        ("a deep workgroup", plugin("", render, reach).replace("(16, 16)", "(8, 8, 2)"), "one deep"),
        (
            "no invocation",
            plugin("", render, reach).replace("@builtin(global_invocation_id) at: vec3<u32>", ""),
            "global_invocation_id",
        ),
        // The validator refuses it first (no subgroup capability is granted).
        ("a subgroup size", with_render_argument("@builtin(subgroup_size) s: u32"), "invalid"),
        (
            "builtins in a struct",
            plugin("struct Ids { @builtin(global_invocation_id) at: vec3<u32>, @builtin(local_invocation_index) i: u32 }", render, reach)
                .replace("@builtin(global_invocation_id) at: vec3<u32>) {", "ids: Ids) {"),
            "each its own argument",
        ),
        (
            "no reach",
            format!("@compute @workgroup_size(16, 16)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {{ {render} }}"),
            "answers its reach",
        ),
        (
            "a reach of i32",
            plugin("", render, "return 0;").replace("fn anicel_reach() -> u32", "fn anicel_reach() -> i32"),
            "answers its reach",
        ),
        (
            "a reach of three sides",
            plugin("", render, "return vec3<u32>();").replace("fn anicel_reach() -> u32", "fn anicel_reach() -> vec3<u32>"),
            "answers its reach",
        ),
    ];
    for (what, source, why) in cases {
        let refused = refusal(&source);
        assert!(refused.why.contains(why), "{what}: refused for another reason — {refused}\n{source}");
    }
}

#[test]
fn a_refusal_names_the_plugins_line() {
    let refused = refusal(&plugin("", "anicel_out(0u);", "let x = 1.5;\nreturn 0u;"));
    assert_eq!((refused.line, refused.why.contains("float")), (7, true), "{refused}");
    // Of what the reach names, the line that is written on.
    let refused = refusal(&plugin("var<private> half = 0.5;", "anicel_out(0u);", "return u32(half * 8);"));
    assert_eq!((refused.line, refused.why.contains("no float in what")), (1, true), "{refused}");
}

#[test]
fn a_float_is_the_hosts_to_answer_however_one_is_written() {
    // 🗣️-Q15 「그리는 코드에서만 float 를 연다」: the source the device is
    // given has the host's answers, and needs the Anicel that has them.
    let cases = [
        ("a literal", "let x = 1.5;", true),
        ("a conversion", "let x = u32(f32(at.x));", true),
        ("one the parser folds", "let x = countOneBits(u32(sqrt(4.0)));", true),
        ("a builtin on an integer", "let x = u32(sqrt(4));", true),
        ("a builtin past a comment", "let x = u32(sqrt /* ( */ (4));", true),
        ("an exponent", "let x = u32(1e3);", true),
        ("a matrix", "let m = mat2x2(1, 0, 0, 1);", true),
        ("a value of the host's", "let x =\nanicel_float(0, 0);", true),
        ("a read between pixels", "let x = pack4xU8(vec4<u32>(anicel_in_between(1, 2)));", true),
        ("none", "let x = 15u;", false),
    ];
    for (what, body, floats) in cases {
        let kernel = opened(&plugin("", body, "return 0u;"));
        assert_eq!(kernel.differs(), [], "{what}: {body}");
        assert_eq!(kernel.needs(), if floats { Anicel(1, 0, 2) } else { Anicel(1, 0, 0) }, "{what}: {body}");
        assert_eq!(kernel.source().ends_with(PRELUDE), !floats, "{what}: {body}");
        assert_eq!(kernel.holds_floats(), floats, "{what}: {body}");
    }
}

#[test]
fn a_reach_beside_floats_is_asked_all_the_same() {
    // What the render keeps in floats is nothing the reach comes to.
    let kernel = opened(&plugin(
        "const FAR = 7u;\nvar<private> turned: mat2x2<f32>;\nvar<private> half = 0.5;\nvar<workgroup> sums: array<f32, 256>;\n\
         fn far() -> u32 { return FAR; }\nfn bent(x: f32) -> f32 { return sin(x) * half; }",
        "turned[0].x = bent(1.0);\nsums[at.x & 15u] = turned[0].x;\nanicel_out(u32(sums[0]) + FAR);",
        "return far();",
    ));
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000)), Ok(7));
}

#[test]
#[should_panic(expected = "each device draws it its own way")]
fn no_picture_of_the_cpus_is_one_devices_own() {
    let own = plugin("const n = u32(exp(1.5) * 9.0);", "anicel_out(n);", "return 0u;");
    assert_eq!(told(&own), [(1, "worked out from numbers alone")], "a constant's own line");
    let _ = opened(&own).render(&picture([1, 1], 0, &[0], &[], &[]), &mut [0]);
}

#[test]
fn a_picture_of_floats_is_the_devices_and_the_cpus() {
    let mut output = [0; 2];
    opened(FLOAT).render(&picture([2, 1], 0, &[pixel(201, 7, 7, 7), pixel(3, 0, 0, 0)], &[], &[]), &mut output).expect("not cut");
    assert_eq!(output, [100, 1], "half the red, the part past the point gone");
}

#[test]
fn a_reach_may_answer_each_side_its_own() {
    let source = plugin("", "anicel_out(0u);", "return vec4<u32>(1u, 2u, 3u, u32(anicel_value(0, 0)));")
        .replace("fn anicel_reach() -> u32", "fn anicel_reach() -> vec4<u32>");
    assert_eq!(opened(&source).reach(&ask(&[[4, 0, 0, 0]], 1_000)), Ok([1, 2, 3, 4]));
}

#[test]
fn an_override_is_what_it_says_it_is() {
    // The host sets none: each is a constant, in its place — a refusal
    // names the line it is written on, and `@id`, which a constant has
    // none of, goes.
    let kernel = opened(&plugin(
        "@id(3) /* 한 줄 */ override strength: u32 = 5u;\noverride twice = strength * 2u;\n@id(\n7\n)\noverride wide = 4;",
        "anicel_out(0u);",
        "return twice + strength + u32(wide);",
    ));
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000)), Ok(19));
    assert_eq!(kernel.differs(), []);
    assert!(!kernel.source().contains("@id"), "{}", kernel.source().split("// ── ").next().unwrap());
    let refused = refusal(&plugin("@id(3) override strength: u32 = 5u;\noverride none: u32;", "", "return 0u;"));
    assert_eq!((refused.line, refused.column), (2, 1), "{refused}");
    let refused = refusal(&plugin("@id(3) override strength: u32 = 5u;", "", "return nothing;"));
    assert_eq!(refused.line, 7, "{refused}");
}

#[test]
fn a_plugin_that_uses_what_was_opened_needs_the_anicel_that_opened_it() {
    let shared = "var<workgroup> tile: array<u32, 256>;\nvar<workgroup> count: atomic<u32>;";
    let render = "anicel_out(0u);";
    let sides = "return vec4<u32>();";
    let needing = [
        ("a float", plugin("", "let x = 1.5;", "return 0u;")),
        ("an override", plugin("override x = 1;", render, "return 0u;")),
        ("a reach for each side", plugin("", render, sides).replace("fn anicel_reach() -> u32", "fn anicel_reach() -> vec4<u32>")),
        ("a big group", plugin("", render, "return 0u;").replace("(16, 16)", "(32, 16)")),
        ("much shared memory", plugin("var<workgroup> much: array<u32, 4096>;", "much[at.x] = 1u;", "return 0u;")),
        ("shared memory in a helper", plugin(&format!("{shared}\nfn first() -> u32 {{ return tile[0]; }}"), "anicel_out(first());", "return 0u;")),
        ("a barrier in a helper", plugin("fn wait() { workgroupBarrier(); }", "wait();", "return 0u;")),
        ("a subtraction", plugin(shared, "atomicSub(&count, 1u);", "return 0u;")),
        ("an atomic stored", plugin(shared, "atomicStore(&count, 1u);", "return 0u;")),
        (
            "an atomic of the own cell stored",
            indexed("var<workgroup> marks: array<atomic<u32>, 256>;", "atomicStore(&marks[i], 4u);"),
        ),
        ("another's cell", plugin(shared, "tile[0] = 1u;", "return 0u;")),
        (
            "more shared memory than every device gives",
            plugin("var<workgroup> much: array<atomic<u32>, 4200>;", "atomicAdd(&much[0], 1u);", "return 0u;"),
        ),
        ("the picture's size", plugin("", "anicel_out(u32(anicel_size().x));", "return 0u;")),
        ("the picture's size, by a helper", plugin("fn wide() -> i32 { return anicel_size().x; }", render, "return u32(wide());")),
    ];
    for (what, source) in needing {
        assert_eq!(opened(&source).needs(), Anicel(1, 0, 2), "{what}:\n{source}");
    }
    let not = plugin(&format!("// 1.5 override\n{shared}"), "atomicAdd(&count, 1u);\nworkgroupBarrier();\nanicel_out(atomicLoad(&count));", "return 0u;");
    assert_eq!(opened(&not).needs(), Anicel(1, 0, 0));
}

#[test]
fn a_plugin_says_what_it_asks_of_a_device() {
    // 🗣️-Q16 「기기 최대까지 열고 얼마나 쓸지는 만드는 사람이 고른다」.
    let small = opened(INVERT).asks();
    assert_eq!(small.past(&EVERY_DEVICE), Vec::<String>::new());
    // 4089 words round up to 16368 bytes, 1 to 16, and the host's own to 16.
    let shared = "var<workgroup> much: array<u32, 4089>;\nvar<workgroup> count: atomic<u32>;";
    let large = opened(&plugin(shared, "much[at.x] = 1u;\natomicAdd(&count, 1u);", "return 0u;").replace("(16, 16)", "(512, 2)"));
    assert_eq!(large.asks(), Asks { invocations: 1024, across: 512, down: 2, shared_bytes: 16400 });
    assert_eq!(
        large.asks().past(&EVERY_DEVICE),
        [
            "1024 invocations a group, of 256",
            "512 invocations across a group, of 256",
            "16400 bytes of a group's shared memory, of 16384",
        ]
    );
    assert_eq!(large.asks().past(&large.asks()), Vec::<String>::new(), "a device that gives just that much");
}

#[test]
fn a_float_in_a_comment_and_a_hex_integer_open() {
    let kernel = opened(&plugin(
        "// halves it: 0.5, 1e3 /* 2.0f */",
        "anicel_out(0xffu); /* 0x1p4 */",
        "return u32(0x1e) + 1u; // 3.5",
    ));
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000)), Ok(31));
}

#[test]
fn a_float_builtins_name_on_a_value_or_an_own_function_opens() {
    // WGSL lets a plugin take the names: `round` here is a number, and
    // `length` the plugin's own, on integers — no float is made.
    let kernel = opened(&plugin(
        "fn length(v: vec2<i32>) -> u32 { return u32(abs(v.x) + abs(v.y)); }",
        "anicel_out(0u);",
        "let round = 2u;\nreturn round + length(vec2<i32>(-3, 4));",
    ));
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000)), Ok(9));
}

#[test]
fn a_read_past_the_input_is_transparent() {
    // Five to the left of a reach of none is off the input: spec 1's
    // `Picture::at` answered None there, and the prelude answers 0.
    let kernel = opened(&plugin(
        "",
        "let here = anicel_here();\nanicel_out(anicel_in(here.x - 5, here.y) | anicel_in(here.x, here.y) << 1u);",
        "return 0u;",
    ));
    let input = [3u32, 5];
    let mut output = [9u32; 2];
    kernel.render(&picture([2, 1], 0, &input, &[], &[]), &mut output).expect("not cut");
    assert_eq!(output, [6, 10]);
}

/// `plugin`'s render, also taking its `local_invocation_index` as `i`.
fn indexed(extra: &str, render_body: &str) -> String {
    plugin(extra, render_body, "return 0u;")
        .replace("at: vec3<u32>) {", "at: vec3<u32>, @builtin(local_invocation_index) i: u32) {")
}

/// A canvas of `size` pixels, pixel `i` the word `word(i)`.
fn canvas(size: [i32; 2], word: impl Fn(u32) -> u32) -> Vec<u32> {
    (0..(size[0] * size[1]) as u32).map(word).collect()
}

#[test]
fn the_row_blur_reads_its_neighbours_after_the_barrier() {
    let kernel = opened(ROW_BLUR);
    let size = [32, 2];
    let input = canvas(size, |i| pixel(i * 7 % 256, i * 13 % 256, 255 - i, 255));
    let mut output = vec![0u32; input.len()];
    kernel.render(&picture(size, 0, &input, &[], &[]), &mut output).expect("not cut");
    for (at, word) in output.iter().enumerate() {
        let (start, i) = (at - at % 16, at % 16);
        let around = [start + i.max(1) - 1, at, start + (i + 1).min(15)];
        let channel = |c: u32| (around.iter().map(|&n| (input[n] >> (8 * c)) & 0xff).sum::<u32>() + 1) / 3;
        assert_eq!(*word, pixel(channel(0), channel(1), channel(2), channel(3)), "pixel {at}");
    }
}

#[test]
fn the_histogram_counts_each_group_from_zero() {
    // Two groups side by side: the second's counts start from zero again
    // (Q6 ⓒ), not from where the first's ended.
    let kernel = opened(HISTOGRAM);
    let size = [16, 8];
    let input = canvas(size, |i| pixel(0, 0, 0, i * 37 % 256));
    let mut output = vec![0u32; input.len()];
    kernel.render(&picture(size, 0, &input, &[], &[]), &mut output).expect("not cut");
    let group = |at: usize| (at % 16) / 8;
    for (at, word) in output.iter().enumerate() {
        let quarter = input[at] >> 30;
        let alike = (0..input.len()).filter(|&n| group(n) == group(at) && input[n] >> 30 == quarter).count();
        assert_eq!(*word, alike as u32, "pixel {at}");
    }
}

#[test]
fn the_group_sum_adds_in_two_steps_a_round() {
    let kernel = opened(GROUP_SUM);
    let size = [8, 16];
    let input = canvas(size, |i| pixel(i * 29 % 256, 1, 2, 3));
    let mut output = vec![0u32; input.len()];
    kernel.render(&picture(size, 0, &input, &[], &[]), &mut output).expect("not cut");
    let sum = |group: usize| input[group * 64..(group + 1) * 64].iter().map(|word| word & 0xff).sum::<u32>();
    assert_eq!(output, (0..input.len()).map(|at| sum(at / 64)).collect::<Vec<_>>());
    assert!(kernel.source().contains("anicel_host_spend_together("), "the round waits at barriers:\n{}", kernel.source());
}

/// `plugin`'s render, also taking its `local_invocation_id` as `lid`.
fn by_axes(extra: &str, render_body: &str) -> String {
    plugin(extra, render_body, "return 0u;")
        .replace("at: vec3<u32>) {", "at: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {")
}

#[test]
fn a_tile_kept_by_its_axes_flips_each_group() {
    // The own cell by the invocation's place in the group, an axis a level.
    let kernel = opened(&by_axes(
        "var<workgroup> tile: array<array<u32, 16>, 16>;",
        "let here = anicel_here();\ntile[lid.y][lid.x] = anicel_in(here.x, here.y);\nworkgroupBarrier();\n\
         anicel_out(tile[15u - lid.y][lid.x]);",
    ));
    let size = [16, 32];
    let input = canvas(size, |i| i.wrapping_mul(2654435761));
    let mut output = vec![0u32; input.len()];
    kernel.render(&picture(size, 0, &input, &[], &[]), &mut output).expect("not cut");
    for (at, word) in output.iter().enumerate() {
        let (x, y) = (at % 16, at / 16);
        let flipped = (y / 16 * 16 + 15 - y % 16) * 16 + x;
        assert_eq!(*word, input[flipped], "pixel ({x}, {y})");
    }
}

#[test]
fn a_cut_in_a_barriers_loop_takes_the_whole_group_out() {
    // The first loop runs `i` turns, so the later invocations spend their
    // share there; the second waits at a barrier each round, and the whole
    // group leaves it on its first turn once any of it was cut — each pixel
    // says how many rounds it ran. The CPU's run stops, rather than waits,
    // if any invocation meets a barrier the others do not.
    let kernel = opened(&indexed(
        "var<workgroup> cells: array<u32, 256>;",
        "var spent = 0u;\nfor (var k = 0u; k < i; k++) { spent += 1u; }\n\
         var rounds = 0u;\n\
         for (var round = 0u; round < 8u; round++) {\ncells[i] = spent + round;\nworkgroupBarrier();\nrounds += 1u;\n}\n\
         anicel_out(spent << 4u | rounds);",
    ));
    let input = [0u32; 256];
    let mut output = [0u32; 256];
    let frame = picture([16, 16], 0, &input, &[], &[]);
    kernel.render(&frame, &mut output).expect("enough to spend");
    assert_eq!(output.to_vec(), (0..256).map(|i| i << 4 | 8).collect::<Vec<u32>>());
    let short = Frame { fuel: 100 * first_turn(&kernel), ..frame };
    assert_eq!(kernel.render(&short, &mut output), Err(Cut));
    assert!(output.iter().all(|word| word & 15 == 0), "no invocation ran a round: {output:?}");
}

#[test]
fn an_endless_barriers_loop_is_cut_with_its_whole_group() {
    // A group of four, so the many rounds before the cut meet quickly.
    let kernel = opened(&plugin("", "loop {\nworkgroupBarrier();\n}", "return 0u;").replace("(16, 16)", "(2, 2)"));
    let input = [0u32; 4];
    let mut output = [0u32; 4];
    let frame = Frame { fuel: 10_000, ..picture([2, 2], 0, &input, &[], &[]) };
    assert_eq!(kernel.render(&frame, &mut output), Err(Cut));
}

#[test]
fn a_barrier_under_a_uniform_load_opens() {
    // The group's most alpha by a max, and its least, negated, by a min.
    let kernel = opened(&plugin(
        "var<workgroup> most: atomic<u32>;\nvar<workgroup> least: atomic<i32>;",
        "let here = anicel_here();\nlet alpha = anicel_in(here.x, here.y) >> 24u;\n\
         atomicMax(&most, alpha);\natomicMin(&least, -i32(alpha));\nworkgroupBarrier();\n\
         let top = workgroupUniformLoad(&most);\nif (top > 128u) {\nworkgroupBarrier();\n}\n\
         anicel_out(top | u32(-atomicLoad(&least)) << 8u);",
        "return 0u;",
    ));
    let input = canvas([16, 16], |i| pixel(0, 0, 0, i * 3 % 211));
    let mut output = vec![0u32; 256];
    kernel.render(&picture([16, 16], 0, &input, &[], &[]), &mut output).expect("not cut");
    assert_eq!(output, vec![210 | 210 << 8; 256]);
}

#[test]
fn a_barriers_loop_is_told_how_often_to_turn_by_what_the_whole_group_reads() {
    for times in ["anicel_frame()", "anicel_time()", "anicel_rate()", "anicel_scale()", "anicel_size().x", "anicel_value(0, 0)"] {
        opened(&plugin("", &format!("for (var k = 0; k < {times}; k++) {{ workgroupBarrier(); }}"), "return 0u;"));
    }
    opened(&plugin("", "for (var k = 0.0; k < anicel_float(0, 0); k += 1.0) { workgroupBarrier(); }", "return 0u;"));
}

#[test]
fn an_own_cell_by_any_mix_of_the_invocations_numbers_opens() {
    // Q9 asks that the index be the invocation's own number alone; how its
    // levels mix the whole index and the axes is the plugin's.
    for (extra, body) in [
        ("var<workgroup> grid: array<array<u32, 8>, 64>;", "grid[i][lid.x] = 1u;"),
        ("var<workgroup> grid: array<array<u32, 8>, 8>;", "grid[lid.x][lid.y] = 1u;"),
    ] {
        let source = by_axes(extra, body).replace("(16, 16)", "(8, 8)");
        opened(&source.replace("at: vec3<u32>,", "at: vec3<u32>, @builtin(local_invocation_index) i: u32,"));
    }
}

/// Why two of a group's may answer otherwise on another device, as
/// [`told`] says it.
const ORDER: &str = "an atomic that swaps";
const ONE_CELL: &str = "shared memory written past";
const UNPARTED: &str = "shared memory written and read";

#[test]
fn what_a_group_may_do_two_ways_is_told_of_at_its_line() {
    // 🗣️-Q14 「권고대로 — 네 묶음 그대로」: opened, each with the line that
    // makes it so. The shared memory is line 1, the render's body begins on
    // line 4.
    let tile = "var<workgroup> tile: array<u32, 256>;";
    let count = "var<workgroup> count: atomic<u32>;";
    let cases = [
        (
            "an in-place tree sum (Q10)",
            indexed(tile, "tile[i] = 1u;\nworkgroupBarrier();\ntile[i] = tile[i] + tile[min(i + 1u, 255u)];"),
            vec![(6, UNPARTED)],
        ),
        ("an exchange (b)", indexed(count, "atomicExchange(&count, 1u);"), vec![(4, ORDER)]),
        ("a compare and exchange (b)", indexed(count, "atomicCompareExchangeWeak(&count, 1u, 2u);"), vec![(4, ORDER)]),
        ("an atomic's answer read (b)", indexed(count, "anicel_out(atomicAdd(&count, 1u));"), vec![(4, ORDER)]),
        ("an atomic stored by all (b)", indexed(count, "atomicStore(&count, i);"), vec![(4, ONE_CELL)]),
        (
            "an atomic read before a barrier (Q8)",
            indexed(count, "atomicAdd(&count, 1u);\nanicel_out(atomicLoad(&count));"),
            vec![(5, UNPARTED)],
        ),
        (
            "an atomic written beside its read (Q8)",
            indexed(count, "atomicAdd(&count, 1u);\nworkgroupBarrier();\nanicel_out(atomicLoad(&count));\natomicAdd(&count, 1u);"),
            vec![(7, UNPARTED)],
        ),
        (
            "an atomic added to and taken the most of",
            indexed(count, "atomicAdd(&count, 1u);\natomicMax(&count, 5u);"),
            vec![(5, UNPARTED)],
        ),
        (
            "an atomic written two ways, each by some",
            indexed(count, "if (i == 0u) { atomicAdd(&count, 1u); } else { atomicOr(&count, 5u); }"),
            vec![(4, UNPARTED)],
        ),
        (
            "an atomic stored by one, added to by another",
            indexed("var<workgroup> marks: array<atomic<u32>, 256>;", "atomicStore(&marks[i], 4u);\natomicAdd(&marks[255u - i], 1u);"),
            vec![(5, UNPARTED)],
        ),
        (
            "a neighbour's read by some, written by the others",
            indexed(tile, "if (i < 128u) {\nanicel_out(tile[i + 128u]);\n} else {\ntile[i] = 5u;\n}"),
            vec![(4, UNPARTED)],
        ),
        ("another's cell written (Q9)", indexed(tile, "tile[255u - i] = 1u;"), vec![(4, ONE_CELL)]),
        ("a cell chosen by data (Q9)", indexed(tile, "tile[anicel_in(0, 0) & 255u] = 1u;"), vec![(4, ONE_CELL)]),
        ("too few cells for the group", indexed("var<workgroup> tile: array<u32, 16>;", "tile[i] = 1u;"), vec![(4, ONE_CELL)]),
        (
            "too few cells for an axis",
            by_axes("var<workgroup> tile: array<array<u32, 16>, 8>;", "tile[lid.y][lid.x] = 1u;"),
            vec![(4, ONE_CELL)],
        ),
        (
            "an axis the group spans left out",
            by_axes("var<workgroup> tile: array<u32, 16>;", "tile[lid.x] = 1u;"),
            vec![(4, ONE_CELL)],
        ),
        (
            "a neighbour read before the barrier",
            indexed(tile, "tile[i] = 1u;\nanicel_out(tile[min(i + 1u, 255u)]);"),
            vec![(5, UNPARTED)],
        ),
        (
            "a write a break carries out, read past (Q9, Q10)",
            indexed(tile, "loop {\ntile[i] = 1u;\nif (anicel_frame() == 0) { break; }\nworkgroupBarrier();\n}\nanicel_out(tile[min(i + 1u, 255u)]);"),
            vec![(9, UNPARTED)],
        ),
        (
            "a write a continue carries round (Q9, Q10)",
            indexed(
                tile,
                "for (var k = 0u; k < 4u; k++) {\nlet other = tile[min(i + 1u, 255u)];\nworkgroupBarrier();\n\
                 tile[i] = other + k;\nif (k == 2u) { continue; }\nworkgroupBarrier();\n}",
            ),
            vec![(5, UNPARTED)],
        ),
        (
            "a write a switch's break carries out (Q9, Q10)",
            indexed(
                tile,
                "switch (anicel_frame()) {\ncase 0: {\ntile[i] = 1u;\nif (anicel_time() == 0) { break; }\n\
                 workgroupBarrier();\n}\ndefault: {}\n}\nanicel_out(tile[min(i + 1u, 255u)]);",
            ),
            vec![(12, UNPARTED)],
        ),
        (
            "a write a continue in a switch carries round (Q9, Q10)",
            indexed(
                tile,
                "for (var k = 0u; k < 4u; k++) {\nlet other = tile[min(i + 1u, 255u)];\nworkgroupBarrier();\n\
                 tile[i] = other + k;\nswitch (k) {\ncase 2u: { continue; }\ndefault: {}\n}\nworkgroupBarrier();\n}",
            ),
            vec![(5, UNPARTED)],
        ),
        (
            "a helper's store into another's cell",
            indexed(&format!("{tile} fn put(at: u32) {{ tile[at] = 1u; }}"), "put(i + 1u);"),
            vec![(1, ONE_CELL)],
        ),
        (
            "a write a helper leaves unparted, by a return too",
            indexed(
                &format!("{tile} fn put(at: u32) {{ tile[at] = 1u; if (anicel_frame() == 0) {{ return; }} workgroupBarrier(); }}"),
                "put(i);\nanicel_out(tile[min(i + 1u, 255u)]);",
            ),
            vec![(5, UNPARTED)],
        ),
        (
            "a helper called twice, once past a write",
            indexed(
                &format!("{tile} fn next(at: u32) -> u32 {{ return tile[min(at + 1u, 255u)]; }}"),
                "anicel_out(next(i));\nworkgroupBarrier();\ntile[i] = 1u;\nanicel_out(next(i));",
            ),
            vec![(1, UNPARTED)],
        ),
        (
            "a helper called twice, once with a cell not the own",
            indexed(&format!("{tile} fn put(at: u32) {{ tile[at] = 1u; }}"), "put(i);\nput(0u);"),
            vec![(1, ONE_CELL)],
        ),
    ];
    for (what, source, lines) in cases {
        assert_eq!(told(&source), lines, "{what}:\n{source}");
    }
}

#[test]
fn any_two_kinds_of_atomics_on_one_word_are_told_of() {
    let kinds = ["Add", "Min", "Max", "And", "Or", "Xor"];
    for (at, one) in kinds.iter().enumerate() {
        for other in &kinds[at + 1..] {
            let source = indexed(
                "var<workgroup> count: atomic<u32>;",
                &format!("atomic{one}(&count, i);\natomic{other}(&count, i);"),
            );
            assert_eq!(told(&source), [(5, UNPARTED)], "{one} and {other}");
        }
    }
}

#[test]
fn what_a_group_does_one_way_is_told_of_nowhere() {
    let tile = "var<workgroup> tile: array<u32, 256>;";
    let count = "var<workgroup> count: atomic<u32>;";
    let put = "fn put(at: u32, what: u32) { tile[at] = what; }\nfn wait() { workgroupBarrier(); }";
    let cases = [
        ("a subtraction beside an add", indexed(count, "atomicAdd(&count, i);\natomicSub(&count, 1u);")),
        ("bits taken out", indexed(count, "atomicAnd(&count, i);\nworkgroupBarrier();\nanicel_out(atomicLoad(&count));")),
        ("bits turned", indexed(count, "atomicXor(&count, i);\natomicXor(&count, 3u);")),
        (
            "an atomic written again a barrier past its read",
            indexed(count, "atomicAdd(&count, 1u);\nworkgroupBarrier();\nanicel_out(atomicLoad(&count));\nworkgroupBarrier();\natomicMax(&count, 9u);"),
        ),
        ("an atomic of the own cell stored", indexed("var<workgroup> marks: array<atomic<u32>, 256>;", "atomicStore(&marks[i], 4u);")),
        ("the own cell by a helper", indexed(&format!("{tile}\n{put}"), "put(i, 1u);\nwait();\nanicel_out(tile[min(i + 1u, 255u)]);")),
        (
            "the own cell by its axes, through a helper",
            by_axes(
                "var<workgroup> grid: array<array<u32, 16>, 16>;\nfn put(own: vec3<u32>) { grid[own.y][own.x] = 1u; }",
                "put(lid);",
            ),
        ),
    ];
    for (what, source) in cases {
        assert_eq!(told(&source), [], "{what}:\n{source}");
    }
}

#[test]
fn a_groups_atomic_comes_to_what_its_name_says() {
    // Each of the group's 256 brings its own number.
    let brought = |i: u32| (i * 7 + 3) & 0x3ff;
    let folded = |first: u32, by: fn(u32, u32) -> u32| (0..256).map(brought).fold(first, by);
    for (atomic, first, all) in [
        ("atomicAdd", 0, folded(0, |a, b| a + b)),
        ("atomicSub", 1 << 20, folded(1 << 20, |a, b| a - b)),
        ("atomicMax", 0, folded(0, u32::max)),
        ("atomicMin", 900, folded(900, u32::min)),
        ("atomicOr", 0, folded(0, |a, b| a | b)),
        ("atomicAnd", 0xffff, folded(0xffff, |a, b| a & b)),
        ("atomicXor", 5, folded(5, |a, b| a ^ b)),
    ] {
        let kernel = opened(&indexed(
            "var<workgroup> count: atomic<u32>;",
            &format!(
                "atomicMax(&count, {first}u);\nworkgroupBarrier();\n{atomic}(&count, (i * 7u + 3u) & 0x3ffu);\n\
                 workgroupBarrier();\nanicel_out(atomicLoad(&count));"
            ),
        ));
        let mut output = vec![0u32; 256];
        kernel.render(&picture([16, 16], 0, &[0; 256], &[], &[]), &mut output).expect("not cut");
        assert_eq!(output, vec![all; 256], "{atomic}");
    }
}

#[test]
fn a_helper_shares_its_group_as_the_render_does() {
    // Two rounds of a sum over neighbours, each half of a round a helper:
    // the device's law, and the CPU's run, follow the calls.
    let kernel = opened(&indexed(
        "var<workgroup> tile: array<u32, 256>;\nvar<workgroup> least: atomic<i32>;\n\
         fn put(at: u32, what: u32) { tile[at] = what; workgroupBarrier(); }\n\
         fn beside(at: u32) -> u32 { return tile[at ^ 1u]; }\n\
         fn rounds(own: u32, times: u32) -> u32 {\n\
         var sum = own;\nfor (var k = 0u; k < times; k++) { put(own, sum); sum += beside(own); workgroupBarrier(); }\nreturn sum;\n}",
        "let sum = rounds(i, 3u);\natomicSub(&least, i32(i));\nworkgroupBarrier();\nanicel_out(sum | u32(-atomicLoad(&least)) << 12u);",
    ));
    assert_eq!(kernel.differs(), []);
    assert!(kernel.source().contains("anicel_host_spend_together("), "the helper's loop waits:\n{}", kernel.source());
    let mut output = vec![0u32; 256];
    let input = [0u32; 256];
    let frame = picture([16, 16], 0, &input, &[], &[]);
    kernel.render(&frame, &mut output).expect("not cut");
    // Each round a cell takes its neighbour's on: (a, b) → (a + b, a + b),
    // then doubled each time.
    let sum = |i: u32| (i + (i ^ 1)) * 4;
    assert_eq!(output, (0..256).map(|i| sum(i) | (255 * 128) << 12).collect::<Vec<u32>>());
    let short = Frame { fuel: 1, ..frame };
    assert_eq!(kernel.render(&short, &mut output), Err(Cut), "cut in the helper, the group with it");
}

#[test]
fn helpers_that_each_call_the_next_twice_are_checked_once_each() {
    // Sixty of them: walked at every call they would never end.
    let mut helpers = "var<workgroup> tile: array<u32, 256>;\nfn put0(own: u32) { tile[own] = own; workgroupBarrier(); }\n".to_string();
    for at in 1..60 {
        helpers.push_str(&format!("fn put{at}(own: u32) {{ put{}(own); put{}(own); }}\n", at - 1, at - 1));
    }
    assert_eq!(opened(&indexed(&helpers, "put59(i);")).differs(), []);
}

#[test]
fn what_the_group_check_refuses_and_why() {
    let tile = "var<workgroup> tile: array<u32, 256>;";
    let cases: [(&str, String, &str); 13] = [
        (
            "a barrier in a helper passed by apart (a)",
            indexed("fn wait() { workgroupBarrier(); }", "if (i == 0u) { wait(); }"),
            "met by the whole group",
        ),
        (
            "a barrier's loop a helper is told how often to turn (a)",
            indexed("fn wait(times: u32) { for (var k = 0u; k < times; k++) { workgroupBarrier(); } }", "wait(3u);\nwait(i);"),
            "left by the whole group at once",
        ),
        (
            "a barrier's loop, its barrier in a helper (a)",
            indexed("fn wait() { workgroupBarrier(); }", "for (var k = 0u; k < i; k++) { wait(); }"),
            "left by the whole group at once",
        ),
        (
            "a barrier a helper's return passes by (a)",
            indexed("fn wait(own: u32) { if (own == 0u) { return; } workgroupBarrier(); }", "wait(i);"),
            "met by the whole group",
        ),
        (
            "a barrier's loop left apart (a)",
            indexed("", "for (var k = 0u; k < i; k++) { workgroupBarrier(); }"),
            "left by the whole group at once",
        ),
        (
            "a barrier's loop some continue apart (a)",
            indexed("", "loop {\nif (i == 0u) { continue; }\nworkgroupBarrier();\nbreak;\n}"),
            "left by the whole group at once",
        ),
        (
            "a barrier's loop some return from (a)",
            indexed("", "loop {\nif (i == 0u) { return; }\nworkgroupBarrier();\n}"),
            "left by the whole group at once",
        ),
        (
            "a barrier's loop its break if leaves apart (a)",
            indexed("", "var k = 0u;\nloop {\nworkgroupBarrier();\ncontinuing {\nk += 1u;\nbreak if k > i;\n}\n}"),
            "left by the whole group at once",
        ),
        (
            "a barrier's loop bound by a local holding the index (a)",
            indexed("", "var n = 0u;\nn = i;\nfor (var k = 0u; k < n; k++) { workgroupBarrier(); }"),
            "left by the whole group at once",
        ),
        (
            "a barrier's loop bound by a local a helper wrote (a)",
            indexed(
                "fn write_x(p: ptr<function, u32>) { *p = u32(anicel_here().x); }",
                "var n = 0u;\nwrite_x(&n);\nfor (var k = 0u; k < n; k++) { workgroupBarrier(); }",
            ),
            "left by the whole group at once",
        ),
        (
            "a barrier passed by after a return (a)",
            indexed("", "loop { if (i == 0u) { return; } break; }\nworkgroupBarrier();"),
            "met by the whole group",
        ),
        (
            "shared memory handed to a helper (naga refuses the pointer)",
            plugin(&format!("{tile}\nfn put(p: ptr<workgroup, array<u32, 256>>) {{ (*p)[0] = 1u; }}"), "put(&tile);", "return 0u;"),
            "'put' is invalid",
        ),
        ("a storage barrier", plugin("", "storageBarrier();", "return 0u;"), "the one barrier"),
    ];
    for (what, source, why) in cases {
        let refused = refusal(&source);
        assert!(refused.why.contains(why), "{what}: refused for another reason — {refused}\n{source}");
    }
}

#[test]
fn a_plugin_reads_the_moment_only_where_a_call_of_it_asks_for_it() {
    // card a-plugin-step-is-keyed-by-a-moment-it-may-not-read: a plugin that
    // asks neither the frame's number nor its time draws alike at every frame.
    let alike = [
        ("the invert", INVERT.to_owned()),
        ("the blur, of its value", BLUR.to_owned()),
        (
            "the rate and the scale",
            plugin("", "anicel_out(u32(anicel_rate() + anicel_scale()));", "return 0u;"),
        ),
    ];
    for (what, source) in alike {
        assert!(!opened(&source).reads_the_moment(), "{what}:\n{source}");
    }
    let asked = |helper: &str, render: &str, reach: &str| plugin(helper, render, reach);
    let reading = [
        ("the frame, in the render", asked("", "anicel_out(u32(anicel_frame()));", "return 0u;")),
        ("the time, in the reach", asked("", "anicel_out(0u);", "return u32(anicel_time());")),
        (
            "in a helper",
            asked(
                "fn shade() -> u32 { return u32(anicel_frame()); }",
                "anicel_out(shade());",
                "return 0u;",
            ),
        ),
        (
            "in a block",
            asked("", "{ anicel_out(u32(anicel_frame())); }", "return 0u;"),
        ),
        (
            "under a branch",
            asked("", "if (at.x == 0u) { anicel_out(u32(anicel_time())); }", "return 0u;"),
        ),
        (
            "under the other branch",
            asked(
                "",
                "if (at.x == 0u) { anicel_out(0u); } else { anicel_out(u32(anicel_time())); }",
                "return 0u;",
            ),
        ),
        (
            "in a case",
            asked(
                "",
                "switch (at.y) { case 0u: { anicel_out(u32(anicel_frame())); } default: {} }",
                "return 0u;",
            ),
        ),
        (
            "in a loop",
            asked(
                "",
                "for (var i = 0; i < 2; i++) { anicel_out(u32(anicel_frame() + i)); }",
                "return 0u;",
            ),
        ),
        (
            "in a helper no one calls",
            asked("fn unused() -> i32 { return anicel_time(); }", "anicel_out(0u);", "return 0u;"),
        ),
    ];
    for (what, source) in reading {
        assert!(opened(&source).reads_the_moment(), "{what}:\n{source}");
    }
}

#[test]
fn a_plugin_opened_uncut_gives_the_device_no_charge_and_the_cpu_its_count() {
    // 🗣️-Q18: 「끊지 않음」 — the device runs it as written; the reach, on
    // the CPU, still ends at the share it is given.
    let kernel = open_uncut(ENDLESS).unwrap_or_else(|refusal| panic!("refused: {refusal}"));
    let plugin_part = kernel.source().split(PRELUDE).next().expect("the plugin comes first");
    assert!(!plugin_part.contains("anicel_host_spend"), "no charge for the device:\n{plugin_part}");
    assert!(plugin_part.contains("anicel_host_enter("), "it enters all the same:\n{plugin_part}");
    assert!(!kernel.cut());
    assert!(opened(ENDLESS).cut());
    assert_eq!(kernel.loops(), opened(ENDLESS).loops());
    assert_eq!(reach_of(&kernel, &ask(&[], 1_000)), Err(Cut), "the CPU's module is counted");
}

/// The names in `folder` (under this crate's), each with `ending` cut off
/// where it is given, sorted.
fn names_in(folder: &str, ending: Option<&str>) -> Vec<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(folder);
    let mut names: Vec<String> = std::fs::read_dir(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .map(|entry| entry.expect("an entry").file_name().to_string_lossy().into_owned())
        .map(|name| match ending {
            Some(ending) => name.strip_suffix(ending).unwrap_or(&name).to_owned(),
            None => name,
        })
        .collect();
    names.sort();
    names
}

// A host reads the SDK's plugins from `sources` alone: an example or a
// fixture added to its folder and not to the list would be one no host's
// tests open.
#[test]
fn the_sources_name_every_example_and_every_fixture() {
    let examples: Vec<_> = crate::sources::EXAMPLES.iter().map(|example| example.name).collect();
    assert_eq!(examples, names_in("../anicel_fx/examples", None));
    let fixtures: Vec<_> = crate::sources::FIXTURES.iter().map(|(name, _)| *name).collect();
    assert_eq!(fixtures, names_in("fixtures", Some(".wgsl")));
    for example in crate::sources::EXAMPLES {
        let path = format!("../anicel_fx/examples/{}/plugin.wgsl", example.name);
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(&path);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), example.wgsl, "{path}");
    }
}

// ── The examples that show the kinds, the moment and a group's sharing ──
// (fx-plugin-sdk-fixes-before-release ④, 2026-12-10: the promises no
// example showed — a point, an angle, a checkbox and a menu; the frame's
// number, time and rate; a group's memory and barrier.)

const IRIS: &str = crate::sources::IRIS.wgsl;
const BLINK: &str = crate::sources::BLINK.wgsl;
const SHARED_BLUR: &str = crate::sources::SHARED_BLUR.wgsl;

/// A run over `size` at canvas `origin`, its input `reach` wider, at
/// `scale_q16`.
fn run_at<'a>(
    origin: [i32; 2],
    size: [i32; 2],
    reach: i32,
    scale_q16: i32,
    input: &'a [u32],
    rows: &'a [u32],
    values: &'a [[i32; 4]],
) -> Frame<'a> {
    Frame {
        out_origin: origin,
        out_size: size,
        in_origin: [origin[0] - reach, origin[1] - reach],
        in_size: [size[0] + 2 * reach, size[1] + 2 * reach],
        scale_q16,
        input,
        rows,
        ..ask(values, 1_000_000)
    }
}

const RED: u32 = 0xff00_00ff;
const BLUE: u32 = 0xffff_0000;
const BLACK: u32 = 0xff00_0000;

/// Iris's values: a center, a radius, a shape, a rotation, the color
/// outside, the layer outside and whether it is inverted — canvas pixels
/// and degrees whole.
fn iris_values(center: [i32; 2], radius: i32, shape: i32, degrees: i32, outside: u32, layer: i32, inverted: bool) -> [[i32; 4]; 7] {
    let channel = |k: u32| (((outside >> (8 * k)) & 0xff) * 65535 / 255) as i32;
    [
        [center[0] << 16, center[1] << 16, 0, 0],
        [radius << 16, 0, 0, 0],
        [shape, 0, 0, 0],
        [degrees << 16, 0, 0, 0],
        [channel(0), channel(1), channel(2), channel(3)],
        [layer, 0, 0, 0],
        [i32::from(inverted), 0, 0, 0],
    ]
}

/// What Iris draws over a 9 × 9 red picture at scale 1, row by row: `I`
/// where the picture shows, `.` where the outside does.
fn iris_drawn(values: &[[i32; 4]], rows: &[u32]) -> Vec<String> {
    let kernel = opened(IRIS);
    let input = vec![RED; 81];
    let mut output = vec![0u32; 81];
    kernel.render(&run_at([0, 0], [9, 9], 0, 1 << 16, &input, rows, values), &mut output).expect("not cut");
    output.chunks(9).map(|row| row.iter().map(|&word| if word == RED { 'I' } else { '.' }).collect()).collect()
}

#[test]
fn iris_shows_the_picture_inside_the_shape_its_menu_picks() {
    let shape = |shape: i32| iris_drawn(&iris_values([4, 4], 2, shape, 0, BLACK, -1, false), &[]);
    assert_eq!(
        shape(0),
        [".........", ".........", "....I....", "...III...", "..IIIII..", "...III...", "....I....", ".........", "........."],
        "a circle of radius 2 about (4, 4)"
    );
    assert_eq!(
        shape(1),
        [".........", ".........", "..IIIII..", "..IIIII..", "..IIIII..", "..IIIII..", "..IIIII..", ".........", "........."],
        "a square"
    );
    assert_eq!(
        shape(2),
        [".........", ".........", "....I....", "...III...", "..IIIII..", "...III...", "....I....", ".........", "........."],
        "a diamond — at radius 2, the circle's pixels"
    );
    assert_ne!(
        iris_drawn(&iris_values([4, 4], 3, 0, 0, BLACK, -1, false), &[]),
        iris_drawn(&iris_values([4, 4], 3, 2, 0, BLACK, -1, false), &[]),
        "at radius 3 the circle takes in what the diamond does not"
    );
}

#[test]
fn iris_turns_its_shape_by_the_angle() {
    let square = |degrees: i32| iris_drawn(&iris_values([4, 4], 2, 1, degrees, BLACK, -1, false), &[]);
    assert_eq!(
        square(45),
        [".........", "....I....", "...III...", "..IIIII..", ".IIIIIII.", "..IIIII..", "...III...", "....I....", "........."],
        "the square turned an eighth: its corners up, down and to the sides"
    );
    assert_eq!(square(90), square(0), "a quarter turn is the square again");
    assert_eq!(square(-45), square(45));
    assert_eq!(square(405), square(45), "past a whole turn");
}

#[test]
fn iris_lays_the_outside_over_the_picture_its_checkbox_turning_the_sides() {
    let inverted = iris_drawn(&iris_values([4, 4], 2, 1, 0, BLACK, -1, true), &[]);
    let plain = iris_drawn(&iris_values([4, 4], 2, 1, 0, BLACK, -1, false), &[]);
    for (inverted, plain) in inverted.iter().zip(&plain) {
        let turned: String = plain.chars().map(|c| if c == 'I' { '.' } else { 'I' }).collect();
        assert_eq!(*inverted, turned);
    }

    let kernel = opened(IRIS);
    let input = vec![RED; 81];
    let rows = vec![BLUE; 81];
    let mut output = vec![0u32; 81];
    let outside = |values: &[[i32; 4]], rows: &[u32], output: &mut [u32]| {
        kernel.render(&run_at([0, 0], [9, 9], 0, 1 << 16, &input, rows, values), output).expect("not cut");
        output[0]
    };
    assert_eq!(outside(&iris_values([4, 4], 2, 0, 0, BLACK, -1, false), &[], &mut output), BLACK, "the color, opaque");
    assert_eq!(outside(&iris_values([4, 4], 2, 0, 0, BLACK, 0, false), &rows, &mut output), BLUE, "the layer slot 0 names, not the color");
    assert_eq!(outside(&iris_values([4, 4], 2, 0, 0, 0, -1, false), &[], &mut output), RED, "a color none of shows lays nothing");
    assert_eq!(
        outside(&iris_values([4, 4], 2, 0, 0, 0x8000_0000, -1, false), &[], &mut output),
        pixel(127, 0, 0, 255),
        "half a black over red, straight: half the red"
    );
    // Over a picture that shows through, what shows of each is weighed.
    let faint = vec![pixel(255, 0, 0, 51); 81];
    kernel
        .render(&run_at([0, 0], [9, 9], 0, 1 << 16, &faint, &[], &iris_values([4, 4], 2, 0, 0, 0x8000_0000, -1, false)), &mut output)
        .expect("not cut");
    assert_eq!(output[0], pixel(42, 0, 0, 153), "half a black over a fifth of a red: a sixth of it red, 0.6 of it");
}

#[test]
fn iris_reads_its_center_and_radius_in_canvas_pixels() {
    let kernel = opened(IRIS);
    let input = vec![RED; 17 * 17];
    let mut output = vec![0u32; 17 * 17];
    let values = iris_values([4, 4], 2, 1, 0, BLACK, -1, false);
    kernel.render(&run_at([0, 0], [17, 17], 0, 2 << 16, &input, &[], &values), &mut output).expect("not cut");
    let at = |x: usize, y: usize| output[y * 17 + x] == RED;
    assert!(at(8, 8) && at(4, 4) && at(12, 12), "twice the canvas's at twice its scale: (8, 8), 4 each way");
    assert!(!at(3, 8) && !at(13, 8) && !at(8, 13));
    assert_eq!(reach_of(&kernel, &run_at([0, 0], [17, 17], 0, 2 << 16, &input, &[], &values)), Ok(0));
}

/// Iris's own sine — its `sine` and `cosine`, cut from the example — each
/// pixel writing it, as Q.14 moved up by one, at value 0's angle and value
/// 1's for each pixel across.
fn iris_sine(cosine: bool) -> Kernel {
    let from = IRIS.find("fn sine").expect("Iris turns by its sine");
    let to = IRIS.find("// Whether `d`").expect("then its shape");
    let call = if cosine { "cosine" } else { "sine" };
    opened(&plugin(
        &IRIS[from..to],
        &format!(
            "let angle = anicel_value(0, 0) + anicel_here().x * anicel_value(1, 0);\n\
             anicel_out(u32({call}(angle) + 16384));"
        ),
        "return 0u;",
    ))
}

#[test]
fn iris_turns_by_a_sine_within_two_thousandths() {
    // From -360° to 360°, a quarter of a degree a pixel.
    let values = [[-360 << 16, 0, 0, 0], [1 << 14, 0, 0, 0]];
    for (kernel, of) in [(iris_sine(false), f64::sin as fn(f64) -> f64), (iris_sine(true), f64::cos)] {
        let mut output = vec![0u32; 2881];
        kernel.render(&run_at([0, 0], [2881, 1], 0, 1 << 16, &output.clone(), &[], &values), &mut output).expect("not cut");
        for (quarter, word) in output.iter().enumerate() {
            let degrees = quarter as f64 / 4.0 - 360.0;
            let said = f64::from(*word as i32 - 16384) / 16384.0;
            let sine = of(degrees.to_radians());
            assert!((said - sine).abs() <= 0.002, "{degrees}°: {said} against {sine}");
        }
    }
}

/// Whether Blink hides the picture at `frame`, at `rate` frames a second,
/// blinking from `from` seconds every `every` seconds for `off` frames.
fn blink_hides(frame: i32, rate: f64, from: f64, every: f64, off: f64) -> bool {
    let kernel = opened(BLINK);
    let q16 = |x: f64| (x * 65536.0).round() as i32;
    let values = [[q16(from), 0, 0, 0], [q16(every), 0, 0, 0], [q16(off), 0, 0, 0]];
    let input = [RED];
    let mut output = [0u32; 1];
    let moment = Frame {
        frame,
        time_q16: q16(f64::from(frame) / rate),
        rate_q16: q16(rate),
        ..run_at([0, 0], [1, 1], 0, 1 << 16, &input, &[], &values)
    };
    kernel.render(&moment, &mut output).expect("not cut");
    match output[0] {
        0 => true,
        RED => false,
        other => panic!("frame {frame}: {other:#x}"),
    }
}

#[test]
fn blink_hides_the_first_frames_of_every_beat_from_its_moment_alone() {
    let hidden = |rate: f64, from: f64, every: f64, off: f64| -> Vec<i32> {
        (0..80).filter(|&frame| blink_hides(frame, rate, from, every, off)).collect()
    };
    assert_eq!(hidden(24.0, 0.0, 1.0, 3.0), [0, 1, 2, 24, 25, 26, 48, 49, 50, 72, 73, 74]);
    assert_eq!(hidden(24.0, 2.0, 1.0, 3.0), [48, 49, 50, 72, 73, 74], "from 2 seconds on: its time");
    assert_eq!(hidden(12.0, 0.0, 1.0, 1.0), [0, 12, 24, 36, 48, 60, 72], "a beat at 12 frames a second: its rate");
    assert_eq!(
        hidden(25.0, 0.0, 0.5, 2.0),
        [0, 1, 13, 14, 26, 27, 39, 40, 52, 53, 65, 66, 78, 79],
        "12.5 frames a beat, rounded half up to 13"
    );
    assert_eq!(hidden(24000.0 / 1001.0, 0.0, 1.0, 1.0), [0, 24, 48, 72], "23.976 frames a second: 24 a beat");
    assert_eq!(hidden(24.0, 0.0, 1.0, 0.0), Vec::<i32>::new(), "none off");
    // No frame hangs on one drawn before it: asked out of order, again and
    // again, each says what it said.
    for frame in [50, 1, 26, 1, 0, 50] {
        assert_eq!(blink_hides(frame, 24.0, 0.0, 1.0, 3.0), frame % 24 < 3, "frame {frame}");
    }
}

#[test]
fn the_shared_blur_draws_what_the_box_blur_draws_wherever_its_groups_fall() {
    let (shared, blur) = (opened(SHARED_BLUR), opened(BLUR));
    let runs = [
        // (origin, size, radius in canvas pixels, scale)
        ([0, 0], [5, 3], 1, 1 << 16),
        ([10, 20], [17, 18], 4, 1 << 16),
        ([3, 7], [33, 20], 1, 1 << 16),
        ([3, 7], [33, 20], 0, 1 << 16),
        ([-5, 9], [20, 17], 3, 1 << 15),
        ([8, 8], [18, 16], 2, 3 << 15),
        ([1, 2], [20, 4], 17, 1 << 16),
    ];
    for (origin, size, radius, scale) in runs {
        let values = [[radius << 16, 0, 0, 0]];
        let reach = reach_of(&blur, &run_at(origin, size, 0, scale, &[], &[], &values)).expect("not cut") as i32;
        assert_eq!(reach_of(&shared, &run_at(origin, size, 0, scale, &[], &[], &values)), Ok(reach as u32));
        let (width, height) = (size[0] + 2 * reach, size[1] + 2 * reach);
        let input: Vec<u32> = (0..width * height)
            .map(|i| pixel((i * 37 % 256) as u32, (i * 11 % 256) as u32, (i * 5 % 256) as u32, (i * 23 % 256) as u32))
            .collect();
        let frame = run_at(origin, size, reach, scale, &input, &[], &values);
        let mut drawn = vec![0u32; (size[0] * size[1]) as usize];
        let mut shared_drawn = drawn.clone();
        blur.render(&frame, &mut drawn).expect("not cut");
        shared.render(&frame, &mut shared_drawn).expect("not cut");
        assert_eq!(shared_drawn, drawn, "{size:?} at {origin:?}, radius {radius} at scale {scale}");
    }
}
