"""Unit tests for PRISM-Q's zero-dependency validation framework."""

from __future__ import annotations

import json
import math
import pathlib
import tempfile
import unittest

import numpy as np

from validation.corpus import ALL_FAMILIES, generate_corpus
from validation.executor import _counts_dict_to_vector
from validation.metrics import (
    compare_density_matrices,
    compare_observables,
    compare_statevectors,
    evaluate_approximate_probabilities,
    get_policy,
)
from validation.minimizer import minimize_failing_case
from validation.oracles import (
    textbook_density_matrix,
    textbook_dynamic_branches,
    textbook_reduced_density_matrix,
    textbook_statevector,
)
from validation.profiles import apply_shard, parse_shard, scan_kani_inventory
from validation.report import render_markdown_report, summarize_payload
from validation.schema import NoiseSpec, OpSpec, ValidationCase
from validation.stats import (
    chi2_survival,
    exact_binomial_pvalue,
    holm_bonferroni,
    two_sample_g_test,
    validate_counts_against_distribution,
)


class TestMetricsAndStats(unittest.TestCase):
    def test_statevector_global_phase_invariance(self) -> None:
        policy = get_policy("exact_dense")
        ref = np.array([1.0, 1j, -1.0, 0.5], dtype=np.complex128)
        ref /= np.linalg.norm(ref)
        shifted = ref * np.exp(1j * 1.2345)
        ok, metrics, _ = compare_statevectors(shifted, ref, policy)
        self.assertTrue(ok)
        self.assertLess(metrics["infidelity"], 1e-14)
        self.assertLess(metrics["max_amp_error"], 1e-14)

    def test_density_matrix_rejects_non_psd(self) -> None:
        policy = get_policy("exact_dense")
        ref = np.diag([0.5, 0.5]).astype(np.complex128)
        bad = np.diag([1.1, -0.1]).astype(np.complex128)
        ok, metrics, _ = compare_density_matrices(bad, ref, policy)
        self.assertFalse(ok)
        self.assertLess(metrics["min_eigenvalue"], -0.05)

    def test_approximate_certified_bound_vs_heuristic(self) -> None:
        ref = np.array([0.5, 0.0, 0.0, 0.5])
        approx = np.array([0.45, 0.05, 0.05, 0.45])  # TVD = 0.10, Bhat = sqrt(0.9) ~ 0.9487
        # Certified F_lb = 0.85 -> sqrt(F_lb) = 0.922 <= 0.9487, sqrt(1-F_lb)=0.387 >= 0.10 -> PASS
        st_ok, _, info_ok, _ = evaluate_approximate_probabilities(
            approx,
            ref,
            certified_fidelity_bound=0.85,
            requested_tolerance=None,
            bond_info={"peak": 2, "cap": 2, "saturated": True},
            is_certified=True,
            policy=get_policy("certified_approximate"),
        )
        self.assertEqual(st_ok, "PASS")
        self.assertTrue(info_ok["bound_respected"])

        # Tight violated certified F_lb = 0.9999 -> FAIL
        st_bad, _, info_bad, _ = evaluate_approximate_probabilities(
            approx,
            ref,
            certified_fidelity_bound=0.9999,
            requested_tolerance=None,
            bond_info={"peak": 2, "cap": 2, "saturated": True},
            is_certified=True,
            policy=get_policy("certified_approximate"),
        )
        self.assertEqual(st_bad, "FAIL")
        self.assertFalse(info_bad["bound_respected"])

        # Heuristic mode does not falsely fail solely for differing from exact
        st_h, _, info_h, _ = evaluate_approximate_probabilities(
            approx,
            ref,
            certified_fidelity_bound=None,
            requested_tolerance=None,
            bond_info=None,
            is_certified=False,
            policy=get_policy("heuristic_approximate"),
        )
        self.assertEqual(st_h, "PASS")
        self.assertFalse(info_h["certified"])

    def test_exact_binomial_and_holm_bonferroni(self) -> None:
        # Fair coin: 5/10 has exact p-value 1.0; 0/10 has 2 * 2^-10 = 1/512
        self.assertAlmostEqual(exact_binomial_pvalue(5, 10, 0.5), 1.0, places=12)
        self.assertAlmostEqual(exact_binomial_pvalue(0, 10, 0.5), 2.0 / 1024.0, places=12)
        # Large n path (> 5000) agrees with symmetry
        self.assertGreater(exact_binomial_pvalue(5000, 10000, 0.5), 0.99)
        self.assertLess(exact_binomial_pvalue(4700, 10000, 0.5), 1e-8)

        ok, recs = holm_bonferroni([0.04, 0.03, 0.5], alpha=0.05)
        self.assertTrue(ok)
        self.assertEqual(len(recs), 3)
        ok_fail, _ = holm_bonferroni([1e-6, 0.4, 0.8], alpha=1e-4)
        self.assertFalse(ok_fail)

    def test_chi2_survival_reference_values(self) -> None:
        # Chi2(df=2) survival is exp(-x/2)
        for x in (0.5, 2.0, 6.0, 15.0):
            self.assertAlmostEqual(chi2_survival(x, 2), math.exp(-0.5 * x), places=10)

    def test_statistical_zero_support_and_underpowered_inconclusive(self) -> None:
        # Zero-probability hit fails deterministically
        st, _, _ = validate_counts_against_distribution(
            np.array([4999, 1, 0, 5000]), np.array([0.5, 0.0, 0.0, 0.5])
        )
        self.assertEqual(st, "FAIL")

        # Underpowered stochastic sample reports INCONCLUSIVE, never silently PASS
        st_inc, _, _ = validate_counts_against_distribution(
            np.array([25, 25]), np.array([0.5, 0.5])
        )
        self.assertEqual(st_inc, "INCONCLUSIVE")

        # Well-powered sample passes
        st_ok, _, _ = validate_counts_against_distribution(
            np.array([4980, 5020]), np.array([0.5, 0.5])
        )
        self.assertEqual(st_ok, "PASS")

        st2, _, _ = two_sample_g_test(np.array([2510, 2490]), np.array([2480, 2520]))
        self.assertEqual(st2, "PASS")

    def test_get_policy_rejects_unknown_and_observables_enforce_rel_tol(self) -> None:
        with self.assertRaises(ValueError):
            get_policy("nonexistent_policy")

        policy = get_policy("exact_dense")
        # abs err = 1e-11 <= obs_abs (1e-10), but for huge ref=1e20, wait: check small ref and large ref.
        # For ref = 1e-11, actual = 2e-11: abs err = 1e-11 <= 1e-10, rel err = 1.0 -> abs passes (near-zero ref).
        ok_small, _, _ = compare_observables(np.array([2e-11]), np.array([1e-11]), policy)
        self.assertTrue(ok_small)
        # For ref = 100.0, actual = 100.0 + 5e-9: abs err = 5e-9 > 1e-10 AND rel err = 5e-11 <= 1e-9 -> passes via rel!
        # Whereas for ref = 100.0, actual = 100.0 + 5e-7: abs err = 5e-7 > 1e-10 AND rel err = 5e-9 > 1e-9 -> FAIL!
        ok_large, _, _ = compare_observables(np.array([100.0 + 5e-9]), np.array([100.0]), policy)
        self.assertTrue(ok_large)
        ok_bad, _, _ = compare_observables(np.array([100.0 + 5e-7]), np.array([100.0]), policy)
        self.assertFalse(ok_bad)

    def test_approximate_bound_validation_hardening(self) -> None:
        ref = np.array([0.5, 0.5])
        approx = np.array([0.5, 0.5])
        policy = get_policy("certified_approximate")

        # Missing certified bound fails unless reported_exact=True
        st_missing, _, info_missing, _ = evaluate_approximate_probabilities(
            approx,
            ref,
            certified_fidelity_bound=None,
            requested_tolerance=None,
            bond_info=None,
            is_certified=True,
            policy=policy,
            reported_exact=False,
        )
        self.assertEqual(st_missing, "FAIL")
        self.assertFalse(info_missing["bound_respected"])

        # Missing bound succeeds when reported_exact=True and exact error is tiny
        st_exact, _, info_exact, _ = evaluate_approximate_probabilities(
            approx,
            ref,
            certified_fidelity_bound=None,
            requested_tolerance=None,
            bond_info=None,
            is_certified=True,
            policy=policy,
            reported_exact=True,
        )
        self.assertEqual(st_exact, "PASS")
        self.assertTrue(info_exact["bound_respected"])

        # NaN or out-of-range certified bound fails
        for bad_bound in (float("nan"), -0.1, 1.5):
            st_bad, _, _, _ = evaluate_approximate_probabilities(
                approx,
                ref,
                certified_fidelity_bound=bad_bound,
                requested_tolerance=None,
                bond_info=None,
                is_certified=True,
                policy=policy,
            )
            self.assertEqual(st_bad, "FAIL")

    def test_binomial_large_n_nan_guards_and_wide_gtest_pooling(self) -> None:
        # Large n symmetry at p = 0.5
        self.assertAlmostEqual(exact_binomial_pvalue(8000, 16000, 0.5), 1.0, places=6)
        self.assertAlmostEqual(
            exact_binomial_pvalue(7900, 16000, 0.5),
            exact_binomial_pvalue(8100, 16000, 0.5),
            places=10,
        )

        # NaN / Inf guards (NaN fails closed to p=0.0)
        self.assertEqual(chi2_survival(float("nan"), 2), 0.0)
        self.assertEqual(chi2_survival(float("inf"), 2), 0.0)
        ok_nan, _ = holm_bonferroni([float("nan"), 0.5], alpha=1e-4)
        self.assertFalse(ok_nan)

        # 1024-outcome uniform distribution with 2000 shots (expected count 1.95 < 5 per bin):
        # putting all 2000 shots on the first 500 outcomes (~51.2% TVD) must FAIL via pooled G-test!
        probs = np.full(1024, 1.0 / 1024.0)
        counts = np.zeros(1024, dtype=np.int64)
        counts[:500] = 4  # sum = 2000
        st, metrics, _ = validate_counts_against_distribution(counts, probs, alpha=1e-4)
        self.assertEqual(st, "FAIL")
        self.assertGreater(metrics["g_df"], 0)

    def test_counts_dict_to_vector_is_lsb_first(self) -> None:
        # Bitstring "10" has char 0 = '1' (c[0]=1) and char 1 = '0' (c[1]=0) -> index 1
        vec = _counts_dict_to_vector({"10": 75, "01": 25}, 2)
        self.assertEqual(vec.tolist(), [0, 75, 25, 0])


class TestOraclesAndMinimizer(unittest.TestCase):
    def test_textbook_oracles_bell_and_dynamic_teleport_check(self) -> None:
        bell = ValidationCase(
            case_id="t_bell",
            family="bell",
            gen_seed=1,
            exec_seed=1,
            num_qubits=2,
            num_clbits=2,
            ops=[OpSpec("h", [0]), OpSpec("cx", [0, 1]), OpSpec("measure", [0], clbit=0), OpSpec("measure", [1], clbit=1)],
        )
        br = textbook_dynamic_branches(bell)
        self.assertTrue(np.allclose(br["clbit_probs"], [0.5, 0.0, 0.0, 0.5]))

        # Bell RDM on qubit 0 is maximally mixed I/2 with entropy 1.0 bit
        bell_u = ValidationCase(
            case_id="t_bell_u",
            family="bell",
            gen_seed=1,
            exec_seed=1,
            num_qubits=2,
            num_clbits=0,
            ops=[OpSpec("h", [0]), OpSpec("cx", [0, 1])],
        )
        sv = textbook_statevector(bell_u)
        self.assertTrue(np.allclose(np.abs(sv) ** 2, [0.5, 0.0, 0.0, 0.5]))
        rho = textbook_density_matrix(bell_u)
        rdm, ent = textbook_reduced_density_matrix(rho, 2, [0])
        self.assertTrue(np.allclose(rdm, 0.5 * np.eye(2)))
        self.assertAlmostEqual(ent, math.log(2.0), places=12)

    def test_minimizer_shrinks_circuit_preserving_predicate(self) -> None:
        # Plant a synthetic predicate: fails whenever circuit contains an RZZ on two qubits
        # after an H gate. Minimizer should shrink 8 ops on 5 qubits down to 2 ops on 2 qubits.
        case = ValidationCase(
            case_id="planted_fail",
            family="synthetic",
            gen_seed=7,
            exec_seed=7,
            num_qubits=5,
            num_clbits=0,
            ops=[
                OpSpec("x", [4]),
                OpSpec("h", [2]),
                OpSpec("ry", [1], [0.73123]),
                OpSpec("cz", [0, 1]),
                OpSpec("rzz", [2, 3], [1.23456]),
                OpSpec("sx", [4]),
                OpSpec("z", [0]),
                OpSpec("t", [1]),
            ],
            noise=NoiseSpec("depolarizing_1q", {"p": 0.05}),
        )

        def predicate(c: ValidationCase) -> bool:
            seen_h = False
            for op in c.ops:
                if op.kind == "h":
                    seen_h = True
                if seen_h and op.kind == "rzz":
                    return True
            return False

        reduced, evals = minimize_failing_case(case, predicate=predicate, max_evaluations=200)
        self.assertTrue(predicate(reduced))
        self.assertEqual(len(reduced.ops), 2)
        self.assertEqual(reduced.num_qubits, 2)
        self.assertIsNotNone(reduced.noise)
        assert reduced.noise is not None
        self.assertEqual(reduced.noise.kind, "none")
        self.assertGreater(evals, 0)

    def test_minimizer_clears_analytical_prunes_params_and_preserves_clbit(self) -> None:
        case = ValidationCase(
            case_id="param_clbit_fail",
            family="synthetic",
            gen_seed=9,
            exec_seed=9,
            num_qubits=3,
            num_clbits=2,
            ops=[
                OpSpec("rx", [0], param_names=["unused"]),
                OpSpec("ry", [2], [0.75], param_names=["theta"]),
                OpSpec("measure", [2]),  # implicit clbit=2 before compaction!
            ],
            param_bindings={"unused": 0.5, "theta": 0.75},
            analytical_expected={"probs": [1.0, 0.0]},
        )

        def predicate(c: ValidationCase) -> bool:
            return any(op.kind == "ry" for op in c.ops) and any(op.kind == "measure" for op in c.ops)

        reduced, _ = minimize_failing_case(case, predicate=predicate, max_evaluations=200)
        self.assertIsNone(reduced.analytical_expected)
        self.assertEqual(set(reduced.param_bindings.keys()), {"theta"})
        self.assertEqual(reduced.num_qubits, 1)
        meas = [op for op in reduced.ops if op.kind == "measure"][0]
        # Implicit clbit from original qubit 2 must be preserved explicitly instead of silently changing to 0
        self.assertEqual(meas.clbit, 2)
        self.assertEqual(reduced.num_clbits, 3)

    def test_report_preserves_status_columns_and_error_separation(self) -> None:
        payload = {
            "profile": "standard",
            "seed": 42,
            "shard": "1/1",
            "alpha": 1e-4,
            "environment": {
                "prism_q_version": "0.40.0",
                "git_commit": "abc1234",
                "git_dirty": False,
                "gpu_available": False,
            },
            "kani_formal_verification": {"total_harnesses": 112, "file_count": 29},
            "failure_artifacts": [],
            "results": [
                {
                    "case_id": "c_exact",
                    "family": "bell",
                    "backend": "statevector",
                    "terminal": "run",
                    "reference": "textbook_numpy",
                    "status": "PASS",
                    "exactness_class": "exact",
                    "primary_error": 1e-15,
                    "gates_used": ["h", "cx"],
                    "reason": "",
                },
                {
                    "case_id": "c_inc",
                    "family": "bell",
                    "backend": "statevector",
                    "terminal": "sample",
                    "reference": "textbook_numpy",
                    "status": "INCONCLUSIVE",
                    "exactness_class": "statistical",
                    "primary_error": 0.02,
                    "gates_used": ["h", "cx"],
                    "reason": "underpowered",
                },
                {
                    "case_id": "c_unsup",
                    "family": "unitary",
                    "backend": "statevector",
                    "terminal": "run",
                    "reference": "textbook_numpy",
                    "status": "UNSUPPORTED",
                    "exactness_class": "exact",
                    "primary_error": None,
                    "gates_used": ["controlled_unitary"],
                    "reason": "not supported",
                },
            ],
        }
        summary = summarize_payload(payload)
        self.assertEqual(summary["totals"]["inconclusive"], 1)
        self.assertEqual(summary["totals"]["unsupported"], 1)
        # Inconclusive row must have status INCONCLUSIVE (not PASS) and exact error excludes statistical/inconclusive
        inc_rows = [r for r in summary["backend_matrix"] if r["exactness_class"] == "statistical"]
        self.assertEqual(inc_rows[0]["status"], "INCONCLUSIVE")
        self.assertAlmostEqual(summary["error_summary"]["exact"]["max"], 1e-15)
        self.assertIsNone(summary["error_summary"]["statistical"]["max"])
        md = render_markdown_report(summary)
        self.assertNotIn("\u2014", md)
        self.assertIn("| Unsupported | Inconclusive |", md)

    def test_corpus_covers_all_24_families_and_shards_partition_deterministically(self) -> None:
        corpus = generate_corpus(seed=42, num_random_cases=24, include_special=True, include_invalid=True)
        fams = {c.family for c in corpus}
        for fam in ALL_FAMILIES:
            self.assertIn(fam, fams, f"missing family {fam}")
        s1 = apply_shard(corpus, *parse_shard("1/3"))
        s2 = apply_shard(corpus, *parse_shard("2/3"))
        s3 = apply_shard(corpus, *parse_shard("3/3"))
        self.assertEqual(len(s1) + len(s2) + len(s3), len(corpus))
        ids = [c.case_id for c in s1 + s2 + s3]
        self.assertEqual(len(ids), len(set(ids)))

    def test_kani_inventory_and_report_rendering(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[2]
        inv = scan_kani_inventory(root)
        self.assertGreater(inv["total_harnesses"], 80)
        payload = {
            "profile": "smoke",
            "seed": 42,
            "shard": "1/1",
            "alpha": 1e-4,
            "environment": {"prism_q_version": "0.40.0", "git_commit": "test", "gpu_available": False},
            "kani_formal_verification": inv,
            "failure_artifacts": [],
            "results": [
                {
                    "case_id": "demo_1",
                    "family": "bell",
                    "backend": "statevector",
                    "terminal": "run",
                    "reference": "textbook_numpy",
                    "status": "PASS",
                    "exactness_class": "exact",
                    "primary_error": 1e-15,
                    "gates_used": ["h", "cx"],
                    "reason": "",
                }
            ],
        }
        summary = summarize_payload(payload)
        md = render_markdown_report(summary)
        self.assertIn("# Correctness and Verification", md)
        self.assertIn("statevector", md)
        self.assertIn(str(inv["total_harnesses"]), md)
        # Ensure JSON serialization succeeds cleanly
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "summary.json"
            p.write_text(json.dumps(summary), encoding="utf-8")
            self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
