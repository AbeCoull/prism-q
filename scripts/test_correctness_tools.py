import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import check_mutations
import coverage_report


class CoverageReportTests(unittest.TestCase):
    def test_merge_records_and_ignore_files_outside_src(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = root / "lcov.info"
            report.write_text(
                "SF:src/a.rs\nDA:2,0\nDA:3,0\nend_of_record\n"
                f"SF:{root / 'src/a.rs'}\nDA:2,3\nDA:4,1\nend_of_record\n"
                "SF:src\\b.rs\nDA:8,0\nend_of_record\n"
                "SF:tests/a.rs\nDA:1,0\nend_of_record\n"
                "SF:../outside.rs\nDA:1,0\nend_of_record\n", encoding="utf-8",
            )
            self.assertEqual(
                coverage_report.read_lcov(report, root),
                {"src/a.rs": {2: 3, 3: 0, 4: 1}, "src/b.rs": {8: 0}},
            )

    def test_empty_or_wrong_checkout_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = root / "lcov.info"
            report.write_text("SF:tests/only.rs\nDA:1,1\nend_of_record\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no src/"):
                coverage_report.read_lcov(report, root)

    def test_changed_lines_include_additions_and_exclude_deletions(self):
        diff = (
            "+++ b/src/a.rs\n@@ -2,2 +2,3 @@\n"
            "@@ -10 +11 @@\n@@ -20,3 +20,0 @@\n"
            "+++ /dev/null\n@@ -1 +0,0 @@\n"
            "+++ b/tests/a.rs\n@@ -0,0 +1,8 @@\n"
        )
        self.assertEqual(coverage_report.changed_lines(diff), {"src/a.rs": {2, 3, 4, 11}})

    def test_unmapped_changes_are_not_reported_as_covered(self):
        report = coverage_report.render_report(
            {"src/a.rs": {1: 2, 2: 0}}, {"src/a.rs": {1, 2, 3}, "src/new.rs": {1, 2}}
        )
        self.assertIn("| src/a.rs | 1 / 2 | 2 | 1 |", report)
        self.assertIn("| src/new.rs | 0 / 0 | - | 2 |", report)


class MutationTests(unittest.TestCase):
    def test_baseline_receives_fresh_source_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.rs"
            source.write_text("original", encoding="utf-8")
            os.utime(source, (1, 1))
            output = root / "output"
            output.mkdir()

            def baseline(command, workspace, env, log, timeout):
                copied = workspace / source.name
                self.assertEqual(copied.read_text(encoding="utf-8"), "original")
                self.assertGreater(copied.stat().st_mtime_ns, source.stat().st_mtime_ns)
                return 100

            with patch.object(check_mutations.subprocess, "check_output", return_value=b"sample.rs\0"), \
                 patch.object(check_mutations, "run_command", side_effect=baseline):
                report = check_mutations.run_mutations(root, output, 1)
            self.assertEqual(report["status"], "baseline_failed")

    def test_only_test_failure_counts_as_caught(self):
        for code, expected in [(100, "caught"), (0, "survived"), (101, "error"),
                               (4, "error"), (-9, "error"), (None, "timeout")]:
            with self.subTest(code=code):
                self.assertEqual(check_mutations.mutation_status(code), expected)

    def test_restore_source_after_every_outcome(self):
        case = check_mutations.Mutation("sample", "sample.rs", "before", "after", "suite", "test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / case.path
            original = b"before\r\n"
            for code in [100, 0, 101, None]:
                with self.subTest(code=code):
                    source.write_bytes(original)
                    def run(*args):
                        self.assertEqual(source.read_bytes(), b"after\n")
                        return code
                    with patch.object(check_mutations, "run_command", side_effect=run):
                        check_mutations.check_mutation(case, root, {}, root, 1)
                    self.assertEqual(source.read_bytes(), original)
            with patch.object(check_mutations, "run_command", side_effect=OSError("launch failed")):
                with self.assertRaises(OSError):
                    check_mutations.check_mutation(case, root, {}, root, 1)
            self.assertEqual(source.read_bytes(), original)

    def test_source_drift_fails_without_running_cargo(self):
        case = check_mutations.Mutation("sample", "sample.rs", "before", "after", "suite", "test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for source in ["missing", "before before"]:
                with self.subTest(source=source):
                    (root / case.path).write_text(source, encoding="utf-8")
                    with patch.object(check_mutations, "run_command") as run:
                        result = check_mutations.check_mutation(case, root, {}, root, 1)
                    self.assertEqual(result["status"], "source_mismatch")
                    run.assert_not_called()

    def test_failed_baseline_prevents_mutations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(check_mutations.subprocess, "check_output", return_value=b""), \
                 patch.object(check_mutations, "run_command", return_value=100), \
                 patch.object(check_mutations, "check_mutation") as mutate:
                report = check_mutations.run_mutations(root, root, 1)
            self.assertEqual(report["status"], "baseline_failed")
            mutate.assert_not_called()

    def test_mutations_match_live_source_tree(self):
        repo_root = Path(__file__).resolve().parent.parent
        for case in check_mutations.MUTATIONS:
            with self.subTest(mutation=case.name):
                source = (repo_root / case.path).read_text(encoding="utf-8")
                self.assertEqual(
                    source.count(case.before),
                    1,
                    f"{case.name}: expected 1 occurrence in {case.path}",
                )


class KaniWiringTests(unittest.TestCase):
    def test_all_kani_proofs_wired_into_ci_and_path_filters(self):
        repo_root = Path(__file__).resolve().parent.parent
        ci = (repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8")

        job_tokens = {}
        for job in ("kani", "kani-index", "kani-neon"):
            inside = False
            tokens = []
            for line in ci.splitlines():
                if line == f"  {job}:":
                    inside = True
                    continue
                if inside and re.match(r"^  [a-z]", line):
                    break
                if inside:
                    m = re.search(r"harness(?:es)?: '([^']*)'", line)
                    if m:
                        tokens.extend(m.group(1).split())
            self.assertTrue(tokens, f"parsed no harnesses for CI job {job}")
            job_tokens[job] = tokens

        filter_for_job = {}
        for job, key in (
            ("kani", "kani_simd"),
            ("kani-index", "kani_index"),
            ("kani-neon", "kani_neon"),
        ):
            m = re.search(rf"emit {key} '([^']+)'", ci)
            self.assertIsNotNone(m, f"missing changes filter for {key}")
            assert m is not None
            filter_for_job[job] = re.compile(m.group(1))

        found = 0
        for path in sorted((repo_root / "src").rglob("*.rs")):
            rel = path.relative_to(repo_root).as_posix()
            lines = path.read_text(encoding="utf-8").splitlines()
            harnesses = []
            for idx, line in enumerate(lines):
                if "#[kani::proof]" in line:
                    fn_name = None
                    is_macro = False
                    for probe in lines[idx + 1 : idx + 30]:
                        if re.search(r"\bfn\s+\$", probe):
                            is_macro = True
                            break
                        m = re.search(r"\bfn\s+([A-Za-z0-9_]+)", probe)
                        if m:
                            fn_name = m.group(1)
                            break
                    if is_macro:
                        continue
                    self.assertIsNotNone(fn_name, f"unparsed #[kani::proof] in {rel}:{idx + 1}")
                    assert fn_name is not None
                    harnesses.append(fn_name)
                else:
                    m = re.match(r"^\s*(rowmul_words_(?:avx2|neon)_[A-Za-z0-9_]+):\s*\d+,", line)
                    if m:
                        harnesses.append(m.group(1))
            for fn_name in harnesses:
                found += 1
                matched_jobs = [
                    job
                    for job, tokens in job_tokens.items()
                    if any(token in fn_name for token in tokens)
                ]
                self.assertTrue(
                    matched_jobs,
                    f"orphaned Kani harness {fn_name} in {rel}",
                )
                for job in matched_jobs:
                    self.assertRegex(
                        rel,
                        filter_for_job[job],
                        f"{rel} ({fn_name}) runs in {job} without matching its changes filter",
                    )
        self.assertGreater(found, 0)


if __name__ == "__main__":
    unittest.main()
