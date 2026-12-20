#!/usr/bin/env python3
"""Unit tests for scripts/arch_audit.py."""

import pathlib
import subprocess
import tempfile
import unittest

import arch_audit


def write(root: pathlib.Path, rel: str, content: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def init_git_repo(root: pathlib.Path) -> str:
    """Initialize a git repo, commit current files, and return the commit SHA."""
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
        )
    run("init", "-q")
    run("config", "user.email", "test@example.com")
    run("config", "user.name", "Test")
    run("add", "-A")
    run("commit", "-q", "-m", "base")
    return run("rev-parse", "HEAD").stdout.strip()


class ArchAuditTests(unittest.TestCase):
    def test_dag_rejects_upward_import_and_allows_downward(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(root, "src/gates/mod.rs", "use crate::error::PrismError;\n")
            write(root, "src/circuit/ok.rs", "use crate::gates::Gate;\n")
            write(root, "src/backend/bad.rs", "use crate::sim::Simulate;\n")
            write(
                root,
                "src/backend/ok_test.rs",
                "use crate::gates::Gate;\n#[cfg(test)]\nmod tests {\n    use crate::sim::Simulate;\n}\n",
            )

            errs = arch_audit.check_dag(root)
            self.assertEqual(len(errs), 1)
            self.assertIn("src/backend/bad.rs:1", errs[0])
            self.assertIn("`backend` (L4) -> `sim` (L6)", errs[0])

    def test_layout_ratchet_against_git_base_without_baseline_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(root, "src/foo/mod.rs", "\n" * 700)
            write(root, "bindings/python/src/big.rs", "\n" * 1600)
            base_sha = init_git_repo(root)

            # Unchanged grandfathered files pass; growing one or adding a new over-budget file fails.
            write(root, "bindings/python/src/big.rs", "\n" * 1601)
            write(root, "src/bar/mod.rs", "\n" * 601)
            write(root, "src/bar/tests.rs", "\n" * 2500)

            errs = arch_audit.check_layout(root, base_sha=base_sha)
            self.assertEqual(len(errs), 2)
            joined = "\n".join(errs)
            self.assertIn("bindings/python/src/big.rs: grew from 1600 to 1601", joined)
            self.assertIn("src/bar/mod.rs: 601 lines, over the 600-line mod.rs budget", joined)

    def test_layout_ratchet_tracks_cu_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(root, "src/gpu/kernels/legacy.cu", "\n" * 1600)
            base_sha = init_git_repo(root)

            write(root, "src/gpu/kernels/legacy.cu", "\n" * 1601)
            write(root, "src/gpu/kernels/new_big.cu", "\n" * 1501)
            write(root, "src/gpu/kernels/new_ok.cu", "\n" * 400)

            errs = arch_audit.check_layout(root, base_sha=base_sha)
            self.assertEqual(len(errs), 2)
            joined = "\n".join(errs)
            self.assertIn("src/gpu/kernels/legacy.cu: grew from 1600 to 1601", joined)
            self.assertIn("src/gpu/kernels/new_big.cu: 1501 lines, over the 1500-line CUDA source file budget", joined)

    def test_bench_internal_forbids_all_pub_leaks_outside_lib_rs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(
                root,
                "src/lib.rs",
                '#[cfg(feature = "bench-internal")]\npub mod __bench {}\n',
            )
            write(
                root,
                "src/sim/leak.rs",
                '#[cfg(feature = "bench-internal")]\npub fn secret_hook() {}\n',
            )
            write(
                root,
                "src/sim/ok.rs",
                '#[cfg(feature = "bench-internal")]\npub(crate) fn internal_hook() {}\n',
            )

            errs = arch_audit.check_bench_internal(root)
            self.assertEqual(len(errs), 1)
            self.assertIn("src/sim/leak.rs", errs[0])

    def test_engine_hygiene_requires_promotion_in_public_api_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(
                root,
                "docs/architecture/public-api.txt",
                "pub mod prism_q::engines::orbit\n",
            )
            write(
                root,
                "src/engines/mod.rs",
                "pub mod orbit;\npub mod draft_engine;\npub(crate) mod stage1_proto;\n",
            )

            errs = arch_audit.check_engine_hygiene(root)
            self.assertEqual(len(errs), 1)
            self.assertIn("`pub mod draft_engine;`", errs[0])

    def test_backend_hygiene_requires_backend_trait_impl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(
                root,
                "src/backend/mod.rs",
                "pub mod real;\npub mod orphan;\npub(crate) mod internal;\n",
            )
            write(root, "src/backend/real/mod.rs", "impl Backend for Real {}\n")
            write(root, "src/backend/orphan/mod.rs", "pub struct Orphan;\n")
            write(root, "src/backend/internal/mod.rs", "pub(crate) struct Internal;\n")

            errs = arch_audit.check_backend_hygiene(root)
            self.assertEqual(len(errs), 1)
            self.assertIn("`pub mod orphan;`", errs[0])

    def test_shift_truncation_rejects_as_u32_shifts_and_allows_lhs_packing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            write(
                root,
                "src/sim/bad.rs",
                "pub fn f(n: usize) -> Option<usize> { 1usize.checked_shl(n as u32) }\n"
                "pub fn g(n: usize) -> usize { 1usize << (n as u32) }\n",
            )
            write(
                root,
                "src/sim/ok.rs",
                "pub fn pack(ci: usize) -> u32 { (ci as u32) << 16 }\n"
                "pub fn safe(n: usize) -> Option<usize> { u32::try_from(n).ok().and_then(|e| 1usize.checked_shl(e)) }\n",
            )
            errs = arch_audit.check_shift_truncation(root)
            self.assertEqual(len(errs), 2)
            self.assertIn("src/sim/bad.rs:1", errs[0])
            self.assertIn("src/sim/bad.rs:2", errs[1])


if __name__ == "__main__":
    unittest.main()
