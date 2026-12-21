//! Environment knobs, parsed once per process. An invalid value warns on stderr and
//! yields the default: readers sit on infallible paths, so a typo must neither fail
//! the run nor pass silently.

/// A count knob: `default` when unset, and when the value does not parse or
/// falls below `min`, with a warning naming the variable.
pub(crate) fn usize_knob(var: &str, default: usize, min: usize) -> usize {
    parse_usize_knob(var, std::env::var(var).ok(), default, min)
}

/// A count override: `None` when unset, and when the value does not parse or
/// falls below `min`, with a warning naming the variable, so the caller's own
/// fallback (detection, a derived budget) applies.
pub(crate) fn usize_override(var: &str, min: usize) -> Option<usize> {
    parse_usize_override(var, std::env::var(var).ok(), min)
}

/// A flag knob: `default` when unset or unrecognized, with a warning naming the
/// variable. Accepts `0`/`false` and `1`/`true` in any case.
pub(crate) fn bool_knob(var: &str, default: bool) -> bool {
    parse_bool_knob(var, std::env::var(var).ok(), default)
}

/// Optional thread count override from `RAYON_NUM_THREADS`, parsed once per process.
///
/// Unset, zero, or unparseable values yield `None` (with a stderr warning on invalid
/// values) so Rayon and the hybrid narrow pool stay on their default sizing.
#[cfg(feature = "parallel")]
pub(crate) fn rayon_num_threads() -> Option<usize> {
    static CACHED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| usize_override("RAYON_NUM_THREADS", 1))
}

/// Parsed state of an optional path environment variable.
#[cfg(any(feature = "gpu", test))]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PathKnob {
    /// Variable is unset; callers use their fallback directory.
    Unset,
    /// Variable is set to an empty string; callers disable disk caching.
    Disabled,
    /// Variable is set to a directory path.
    Path(std::path::PathBuf),
}

/// Read an optional path override, distinguishing unset from an explicit empty value.
#[cfg(feature = "gpu")]
pub(crate) fn path_knob(var: &str) -> PathKnob {
    parse_path_knob(std::env::var_os(var))
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn parse_path_knob(raw: Option<std::ffi::OsString>) -> PathKnob {
    match raw {
        None => PathKnob::Unset,
        Some(val) if val.is_empty() => PathKnob::Disabled,
        Some(val) => PathKnob::Path(std::path::PathBuf::from(val)),
    }
}

/// `PRISM_BENCH_VARIANT=<letter>`, read once. `a` is the base; each switched change in one
/// interleaved run claims its own letter. Branch on it coarsely, never in a gate inner loop.
#[cfg(feature = "bench-internal")]
pub(crate) fn bench_variant(letter: char) -> bool {
    static VARIANT: std::sync::OnceLock<Option<char>> = std::sync::OnceLock::new();
    let variant = VARIANT.get_or_init(|| {
        let value = std::env::var("PRISM_BENCH_VARIANT").ok()?;
        let mut chars = value.chars();
        let first = chars.next()?;
        chars.next().is_none().then_some(first)
    });
    *variant == Some(letter)
}

/// [`bench_variant`]`('b')`.
#[cfg(feature = "bench-internal")]
pub(crate) fn bench_variant_b() -> bool {
    bench_variant('b')
}

pub(crate) fn parse_usize_knob(
    var: &str,
    raw: Option<String>,
    default: usize,
    min: usize,
) -> usize {
    parse_usize_override(var, raw, min).unwrap_or(default)
}

pub(crate) fn parse_usize_override(var: &str, raw: Option<String>, min: usize) -> Option<usize> {
    let raw = raw?;
    match raw.trim().parse::<usize>() {
        Ok(n) if n >= min => Some(n),
        Ok(n) => {
            eprintln!("warning: {var}={n} is below the minimum of {min}; ignoring it.");
            None
        }
        Err(_) => {
            eprintln!("warning: {var}={raw:?} is not a count; ignoring it.");
            None
        }
    }
}

pub(crate) fn parse_bool_knob(var: &str, raw: Option<String>, default: bool) -> bool {
    let Some(raw) = raw else {
        return default;
    };
    match raw.trim() {
        "0" => false,
        "1" => true,
        other if other.eq_ignore_ascii_case("false") => false,
        other if other.eq_ignore_ascii_case("true") => true,
        other => {
            eprintln!("warning: {var}={other:?} is not a flag; using {default}.");
            default
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The readers cache per process, so the parsers are exercised directly
    // rather than through the environment.
    #[test]
    fn a_count_knob_falls_back_on_anything_it_cannot_use() {
        let parse = |raw: &str| parse_usize_knob("PRISM_TEST", Some(raw.into()), 7, 1);
        assert_eq!(parse("4"), 4);
        assert_eq!(parse(" 4 "), 4);
        assert_eq!(parse("abc"), 7, "unparseable falls back");
        assert_eq!(parse("-1"), 7, "negative falls back");
        assert_eq!(parse("0"), 7, "below the minimum falls back");
        assert_eq!(parse(""), 7, "empty falls back");
        assert_eq!(parse_usize_knob("PRISM_TEST", None, 7, 1), 7);
    }

    #[test]
    fn a_count_override_is_absent_when_it_cannot_be_used() {
        let parse = |raw: &str| parse_usize_override("PRISM_TEST", Some(raw.into()), 0);
        assert_eq!(parse("20"), Some(20));
        assert_eq!(parse("0"), Some(0), "the minimum itself is accepted");
        assert_eq!(parse("abc"), None, "unparseable is absent, not zero");
        assert_eq!(parse("2e1"), None);
        assert_eq!(parse_usize_override("PRISM_TEST", None, 0), None);
    }

    #[test]
    fn a_bool_knob_parses_explicit_flags_and_falls_back_on_unrecognized() {
        for default in [false, true] {
            assert_eq!(parse_bool_knob("PRISM_TEST_BOOL", None, default), default);
            for raw in ["0", " 0 ", "false", "FALSE", "False", " false "] {
                assert!(
                    !parse_bool_knob("PRISM_TEST_BOOL", Some(raw.into()), default),
                    "raw={raw:?} default={default}"
                );
            }
            for raw in ["1", " 1 ", "true", "TRUE", "True", " true "] {
                assert!(
                    parse_bool_knob("PRISM_TEST_BOOL", Some(raw.into()), default),
                    "raw={raw:?} default={default}"
                );
            }
            for raw in ["", "yes", "no", "2", "on", "off", "abc"] {
                assert_eq!(
                    parse_bool_knob("PRISM_TEST_BOOL", Some(raw.into()), default),
                    default,
                    "unrecognized raw={raw:?} should fall back to default={default}"
                );
            }
        }
    }

    #[test]
    fn disable_knobs_treat_zero_and_false_as_enabled() {
        for var in [
            "PRISM_NO_AVX2_2Q",
            "PRISM_NO_AVX2_KRAUS",
            "PRISM_NO_QFT_BLOCK",
            "PRISM_NO_REORDER",
        ] {
            let enabled = |raw: Option<&str>| !parse_bool_knob(var, raw.map(str::to_owned), false);
            assert!(enabled(None), "{var} unset keeps feature enabled");
            assert!(enabled(Some("0")), "{var}=0 keeps feature enabled");
            assert!(enabled(Some("false")), "{var}=false keeps feature enabled");
            assert!(enabled(Some("FALSE")), "{var}=FALSE keeps feature enabled");
            assert!(!enabled(Some("1")), "{var}=1 disables feature");
            assert!(!enabled(Some("true")), "{var}=true disables feature");
            assert!(!enabled(Some("TRUE")), "{var}=TRUE disables feature");
        }
    }

    #[test]
    fn rayon_num_threads_rejects_zero_empty_and_invalid() {
        let parse = |raw: Option<&str>| {
            parse_usize_override("RAYON_NUM_THREADS", raw.map(str::to_owned), 1)
        };
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("1")), Some(1));
        assert_eq!(parse(Some(" 8 ")), Some(8));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("-2")), None);
        assert_eq!(parse(Some("abc")), None);
    }

    #[test]
    fn path_knob_distinguishes_unset_empty_and_non_empty() {
        use std::ffi::OsString;
        use std::path::PathBuf;

        assert_eq!(parse_path_knob(None), PathKnob::Unset);
        assert_eq!(
            parse_path_knob(Some(OsString::from(""))),
            PathKnob::Disabled
        );
        assert_eq!(
            parse_path_knob(Some(OsString::from("/custom/ptx"))),
            PathKnob::Path(PathBuf::from("/custom/ptx"))
        );
    }
}
