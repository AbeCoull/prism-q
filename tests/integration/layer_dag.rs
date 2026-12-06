//! Enforces the layered module DAG under `src/` for production code.
//!
//! Every top level module under `src/` belongs to a numbered layer, and production
//! code may import only from strictly lower layers (or its own module), apart
//! from the pinned path compatibility re-export listed in `ALLOWED_UPWARD`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const LAYERS: &[(&str, usize)] = &[
    ("env_knobs", 0),
    ("hash", 0),
    ("metadata", 0),
    ("parity", 0),
    ("pauli", 0),
    ("rng", 0),
    ("error", 1),
    ("platform", 1),
    ("limits", 2),
    ("linalg", 2),
    ("observable", 2),
    ("threading", 2),
    ("gates", 3),
    ("circuit", 4),
    ("pulse", 4),
    ("circuits", 5),
    ("distributed", 5),
    ("gpu", 5),
    ("backend", 6),
    ("engines", 7),
    ("sim", 8),
    ("qec", 9),
];

/// Pinned upward edges retained for public path compatibility: `(rel_path, target_module)`.
const ALLOWED_UPWARD: &[(&str, &str)] = &[
    // `pub mod prepared { pub use crate::sim::prepared::PreparedCircuit; }`
    ("src/circuit/mod.rs", "sim"),
];

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn layer_map() -> BTreeMap<&'static str, usize> {
    LAYERS.iter().copied().collect()
}

fn is_test_only_file(rel: &str) -> bool {
    let name = Path::new(rel)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    name == "lib.rs"
        || name == "test_support.rs"
        || name == "tests.rs"
        || name.ends_with("_tests.rs")
        || name.ends_with("_proofs.rs")
        || name == "avx2_model.rs"
        || name == "neon_model.rs"
        || rel.contains("/tests/")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident(String),
    ColonColon,
    Hash,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Semi,
    Other,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn tokenize_rust(src: &str) -> Vec<(usize, Token)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment.
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment.
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#.
        let raw_prefix = if b == b'r' {
            Some(i + 1)
        } else if (b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'r' {
            Some(i + 2)
        } else {
            None
        };
        if let Some(mut j) = raw_prefix {
            let mut hashes = 0usize;
            while j < len && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < len && bytes[j] == b'"' {
                i = j + 1;
                while i < len {
                    if bytes[i] == b'\n' {
                        line += 1;
                        i += 1;
                    } else if bytes[i] == b'"' {
                        let mut k = i + 1;
                        let mut matched = 0usize;
                        while matched < hashes && k < len && bytes[k] == b'#' {
                            matched += 1;
                            k += 1;
                        }
                        if matched == hashes {
                            i = k;
                            break;
                        }
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
                tokens.push((line, Token::Other));
                continue;
            }
        }
        // Normal, byte, or C string literal.
        let str_start = if b == b'"' {
            Some(i + 1)
        } else if (b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'"' {
            Some(i + 2)
        } else {
            None
        };
        if let Some(next) = str_start {
            i = next;
            while i < len {
                match bytes[i] {
                    b'\\' => {
                        if i + 1 < len && bytes[i + 1] == b'\n' {
                            line += 1;
                        }
                        i = (i + 2).min(len);
                    }
                    b'\n' => {
                        line += 1;
                        i += 1;
                    }
                    b'"' => {
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }
            tokens.push((line, Token::Other));
            continue;
        }
        // Char or byte literal (distinct from lifetimes like `'a`).
        let char_start = if b == b'\'' {
            Some(i + 1)
        } else if b == b'b' && i + 1 < len && bytes[i + 1] == b'\'' {
            Some(i + 2)
        } else {
            None
        };
        if let Some(start) = char_start {
            if start < len && bytes[start] == b'\\' {
                let mut k = start + 2;
                while k < len && bytes[k] != b'\'' && bytes[k] != b'\n' {
                    k += 1;
                }
                if k < len && bytes[k] == b'\'' {
                    i = k + 1;
                    tokens.push((line, Token::Other));
                    continue;
                }
            } else if start < len {
                let ch_len = src[start..].chars().next().map_or(1, char::len_utf8);
                if start + ch_len < len && bytes[start + ch_len] == b'\'' {
                    i = start + ch_len + 1;
                    tokens.push((line, Token::Other));
                    continue;
                }
            }
            i += 1;
            tokens.push((line, Token::Other));
            continue;
        }
        // Raw identifier `r#ident`.
        if b == b'r' && i + 2 < len && bytes[i + 1] == b'#' && is_ident_start(bytes[i + 2]) {
            let start = i + 2;
            i = start + 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push((line, Token::Ident(src[start..i].to_string())));
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push((line, Token::Ident(src[start..i].to_string())));
            continue;
        }
        if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
            tokens.push((line, Token::ColonColon));
            i += 2;
            continue;
        }
        let tok = match b {
            b'#' => Token::Hash,
            b'[' => Token::LBracket,
            b']' => Token::RBracket,
            b'{' => Token::LBrace,
            b'}' => Token::RBrace,
            b';' => Token::Semi,
            _ => Token::Other,
        };
        tokens.push((line, tok));
        i += 1;
    }
    tokens
}

/// True when the token slice inside `#[...]` is a `cfg(...)` gating test or Kani code.
fn is_test_or_kani_cfg(attr_tokens: &[(usize, Token)]) -> bool {
    let Some((_, Token::Ident(head))) = attr_tokens.first() else {
        return false;
    };
    if head != "cfg" {
        return false;
    }
    attr_tokens
        .iter()
        .any(|(_, tok)| matches!(tok, Token::Ident(id) if id == "test" || id == "kani"))
}

/// Skip the item or statement following a `#[cfg(test)]` / `#[cfg(kani)]` attribute.
fn skip_annotated_item(tokens: &[(usize, Token)], mut i: usize) -> usize {
    // Skip any stacked outer attributes before the item itself.
    while i + 1 < tokens.len() && tokens[i].1 == Token::Hash && tokens[i + 1].1 == Token::LBracket {
        i += 2;
        let mut bracket_depth = 1usize;
        while i < tokens.len() && bracket_depth > 0 {
            match tokens[i].1 {
                Token::LBracket => bracket_depth += 1,
                Token::RBracket => bracket_depth -= 1,
                _ => {}
            }
            i += 1;
        }
    }
    // Skip until either the item's terminating `;` at brace depth 0 or the closing `}`
    // of its body block.
    let mut brace_depth = 0usize;
    let mut saw_brace = false;
    while i < tokens.len() {
        match tokens[i].1 {
            Token::LBrace => {
                brace_depth += 1;
                saw_brace = true;
            }
            Token::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                if saw_brace && brace_depth == 0 {
                    return i + 1;
                }
            }
            Token::Semi if brace_depth == 0 => {
                return i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    i
}

#[test]
fn all_top_level_src_modules_have_a_layer() {
    let src_dir = manifest_dir().join("src");
    let mut actual = BTreeSet::new();
    for entry in std::fs::read_dir(&src_dir).expect("read src/") {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if path.is_dir() {
            actual.insert(name.to_string());
        } else if let Some(stem) = name.strip_suffix(".rs") {
            if stem == "lib" || stem == "test_support" || stem.ends_with("_tests") {
                continue;
            }
            actual.insert(stem.to_string());
        }
    }
    let expected: BTreeSet<String> = LAYERS.iter().map(|&(m, _)| m.to_string()).collect();
    let missing: Vec<_> = actual.difference(&expected).collect();
    let stale: Vec<_> = expected.difference(&actual).collect();
    assert!(
        missing.is_empty() && stale.is_empty(),
        "top-level src/ modules drifted from LAYERS table: missing={missing:?}, stale={stale:?}"
    );
}

#[test]
fn src_non_test_code_respects_layered_dag() {
    let root = manifest_dir();
    let layers = layer_map();
    let allowed: BTreeSet<(&str, &str)> = ALLOWED_UPWARD.iter().copied().collect();
    let mut seen_allowed: BTreeSet<(String, String)> = BTreeSet::new();
    let mut violations: Vec<String> = Vec::new();

    let mut files = Vec::new();
    collect_rs_files(&root.join("src"), &mut files);

    for path in files {
        let rel = path
            .strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        if is_test_only_file(&rel) {
            continue;
        }
        let rel_in_src = rel.strip_prefix("src/").unwrap();
        let owner = match rel_in_src.split_once('/') {
            Some((dir, _)) => dir,
            None => rel_in_src.strip_suffix(".rs").unwrap(),
        };
        let owner_layer = *layers
            .get(owner)
            .unwrap_or_else(|| panic!("unclassified src module `{owner}` ({rel})"));
        let is_module_root = !rel_in_src.contains('/') || rel_in_src == format!("{owner}/mod.rs");

        let source = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let tokens = tokenize_rust(&source);

        let mut i = 0usize;
        let mut brace_depth = 0usize;
        let mut inline_mod_depths: Vec<usize> = Vec::new();
        let mut pending_inline_mod = false;

        while i < tokens.len() {
            // Skip `#[cfg(test)]` and `#[cfg(kani)]` items.
            if i + 1 < tokens.len()
                && tokens[i].1 == Token::Hash
                && tokens[i + 1].1 == Token::LBracket
            {
                let attr_start = i + 2;
                let mut j = attr_start;
                let mut bracket_depth = 1usize;
                while j < tokens.len() && bracket_depth > 0 {
                    match tokens[j].1 {
                        Token::LBracket => bracket_depth += 1,
                        Token::RBracket => bracket_depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                let attr_end = j.saturating_sub(1);
                if is_test_or_kani_cfg(&tokens[attr_start..attr_end]) {
                    i = skip_annotated_item(&tokens, j);
                    continue;
                }
                i = j;
                continue;
            }

            match &tokens[i].1 {
                Token::Ident(id) if id == "mod" => {
                    // Track inline `mod <name> { ... }` blocks so `super::` inside them is allowed.
                    if i + 2 < tokens.len()
                        && matches!(tokens[i + 1].1, Token::Ident(_))
                        && tokens[i + 2].1 == Token::LBrace
                    {
                        pending_inline_mod = true;
                    }
                }
                Token::LBrace => {
                    brace_depth += 1;
                    if pending_inline_mod {
                        inline_mod_depths.push(brace_depth);
                        pending_inline_mod = false;
                    }
                }
                Token::RBrace => {
                    if inline_mod_depths.last().copied() == Some(brace_depth) {
                        inline_mod_depths.pop();
                    }
                    brace_depth = brace_depth.saturating_sub(1);
                }
                Token::Ident(id) if id == "crate" => {
                    if i + 2 < tokens.len()
                        && tokens[i + 1].1 == Token::ColonColon
                        && let Token::Ident(target) = &tokens[i + 2].1
                        && let Some(&target_layer) = layers.get(target.as_str())
                        && target != owner
                        && target_layer >= owner_layer
                    {
                        if allowed.contains(&(rel.as_str(), target.as_str())) {
                            seen_allowed.insert((rel.clone(), target.clone()));
                        } else {
                            violations.push(format!(
                                "{rel}:{} ({owner}, layer {owner_layer}) imports crate::{target} (layer {target_layer})",
                                tokens[i].0
                            ));
                        }
                    }
                }
                Token::Ident(id)
                    if is_module_root
                        && inline_mod_depths.is_empty()
                        && id == "super"
                        && i + 1 < tokens.len()
                        && tokens[i + 1].1 == Token::ColonColon =>
                {
                    violations.push(format!(
                        "{rel}:{} ({owner}, layer {owner_layer}) uses `super::` at module root; import lower layers via `crate::`",
                        tokens[i].0
                    ));
                }
                _ => {}
            }
            i += 1;
        }
    }

    assert!(
        violations.is_empty(),
        "src/ layer DAG violations ({}):\n{}",
        violations.len(),
        violations.join("\n")
    );

    for &(file, target) in ALLOWED_UPWARD {
        assert!(
            seen_allowed.contains(&(file.to_string(), target.to_string())),
            "stale ALLOWED_UPWARD entry ({file:?}, {target:?}); remove it from layer_dag.rs"
        );
    }
}
