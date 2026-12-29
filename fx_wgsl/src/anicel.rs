//! WHICH ANICEL READS A PLUGIN: what this spec gained after Anicel 1.0.0,
//! each with the version that first reads it — the one table both sides
//! ask. `anicel-fx pack` writes a plugin the newest of what it uses
//! ([`crate::Kernel::needs`]), and an app built with this crate reads what
//! needs no version past the table's newest ([`Anicel::is_read_here`]).
//!
//! 🗣️유저 2026-12-19 a-plugin-says-which-anicel-it-needs-Q1 「그렇게하자.」
//! (the choice: 「적는다 — 묶는 명령이 알아서 적고, 앱이 읽고 안내한다」): a
//! plugin that uses what an older Anicel does not know was refused there in
//! the shader's words, and nothing said that a newer app would read it. No
//! maker writes the version: the command knows it.
//!
//! ⛔Not the app's own version: a build between two releases reads what the
//! next one will, and one released after the table's newest reads no more
//! than the table says.

use crate::SPENDS;

/// A version of Anicel: major, minor, patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Anicel(pub u32, pub u32, pub u32);

/// The first that reads what the check opened (check.rs
/// [`crate::check::Found::opened`]): floats, shared memory as the maker
/// writes it and in what the render calls, each atomic, overrides, a reach
/// for each side, and a group past what every device gives.
pub(crate) const OPENED: Anicel = Anicel(1, 0, 2);

/// What a later one first read: the functions of its own a plugin may have,
/// and the host's it may call.
pub(crate) const SINCE: [(&str, Anicel); 5] = [
    (SPENDS, Anicel(1, 0, 1)),
    ("anicel_float", OPENED),
    ("anicel_in_between", OPENED),
    ("anicel_row_between", OPENED),
    ("anicel_size", OPENED),
];

/// The first Anicel that reads a plugin with the functions it `has`.
pub(crate) fn needed(has: impl Fn(&str) -> bool) -> Anicel {
    SINCE.iter().filter(|(name, _)| has(name)).map(|&(_, since)| since).fold(Anicel::FIRST, Anicel::max)
}

impl Anicel {
    /// The first that reads spec 2.
    pub(crate) const FIRST: Anicel = Anicel(1, 0, 0);

    /// The version `text` names — `1.0.1`, as this writes it — or none.
    pub fn named(text: &str) -> Option<Anicel> {
        let mut numbers = text.split('.').map(|number| {
            number.bytes().all(|byte| byte.is_ascii_digit()).then(|| number.parse().ok()).flatten()
        });
        let named = Anicel(numbers.next()??, numbers.next()??, numbers.next()??);
        numbers.next().is_none().then_some(named)
    }

    /// Whether an app built with this crate reads a plugin that needs this
    /// one.
    pub fn is_read_here(self) -> bool {
        self <= needed(|_| true)
    }
}

impl std::fmt::Display for Anicel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.0, self.1, self.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PRELUDE, REACH, RENDER, open};

    #[test]
    fn a_plugin_needs_the_first_anicel_that_reads_all_it_has() {
        let plain = "fn anicel_reach() -> u32 { return 0u; }\n@compute @workgroup_size(8, 8)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) { anicel_out(0u); }\n";
        let needs = |source: &str| open(source).map(|kernel| kernel.needs().to_string());
        assert_eq!(needs(plain).as_deref(), Ok("1.0.0"));
        assert_eq!(needs(&format!("{plain}fn anicel_spends() -> u32 {{ return 1u; }}\n")).as_deref(), Ok("1.0.1"));
        let named = format!("{plain}fn spends() -> u32 {{ return 1u; }}\n// anicel_spends\n");
        assert_eq!(needs(&named).as_deref(), Ok("1.0.0"), "a name in a comment is no function");
    }

    #[test]
    fn a_version_is_three_numbers_and_nothing_else() {
        assert_eq!(Anicel::named("1.0.1"), Some(Anicel(1, 0, 1)));
        assert_eq!(Anicel::named("12.3.45"), Some(Anicel(12, 3, 45)));
        for text in ["", "1", "1.0", "1.0.1.2", "1.0.", "1.0.x", "1.0.+1", "1.0.-1", " 1.0.1", "v1.0.1", "1.0.4294967296"] {
            assert_eq!(Anicel::named(text), None, "{text:?}");
        }
    }

    #[test]
    fn what_needs_no_version_past_the_tables_newest_is_read_here() {
        let newest = SINCE.iter().map(|&(_, since)| since).max().expect("a row");
        let Anicel(major, minor, patch) = newest;
        for (asked, read) in [
            (Anicel::FIRST, true),
            (newest, true),
            (Anicel(major, minor, patch + 1), false),
            (Anicel(major, minor + 1, 0), false),
            (Anicel(major + 1, 0, 0), false),
        ] {
            assert_eq!(asked.is_read_here(), read, "{asked}");
        }
    }

    /// 🚨A NAME THE SPEC GAINS COMES WITH ITS VERSION: what a plugin may
    /// have or call is what 1.0.0 read and the table, so one more here is
    /// one the table is told of.
    #[test]
    fn every_name_of_the_spec_is_the_first_anicels_or_the_tables() {
        let first = [
            RENDER,
            REACH,
            "anicel_frame",
            "anicel_here",
            "anicel_in",
            "anicel_out",
            "anicel_rate",
            "anicel_row",
            "anicel_scale",
            "anicel_time",
            "anicel_value",
        ];
        let called = PRELUDE.lines().filter_map(|line| line.strip_prefix("fn ")?.split('(').next());
        let mut spec: Vec<_> =
            called.filter(|name| name.starts_with("anicel_") && !name.starts_with("anicel_host_")).collect();
        spec.extend([RENDER, REACH, SPENDS]);
        let mut known: Vec<_> = first.into_iter().chain(SINCE.iter().map(|&(name, _)| name)).collect();
        spec.sort_unstable();
        known.sort_unstable();
        assert_eq!(spec, known, "SINCE is told what a later Anicel first read");
    }
}
