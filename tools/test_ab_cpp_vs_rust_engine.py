"""Offline unit tests for tools/ab_cpp_vs_rust_engine.py (Gate 2, Gate 4 tokens, Gate 5, E1 mode).

    python -m unittest tools.test_ab_cpp_vs_rust_engine
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ab_cpp_vs_rust_engine as AB  # noqa: E402


def _make_seq(prefix_len: int, tag: int, total: int = 256) -> list[int]:
    seq = list(range(1000, 1000 + total))
    if prefix_len < total:
        seq[prefix_len] = 9000 + tag
    return seq


def _mtp_rows(acc_pcts: list[float | None]) -> list[dict]:
    rows = []
    for p in acc_pcts:
        rows.append({
            "acc_ok": None if p is None else int(round(p)),
            "acc_tot": None if p is None else 100,
            "acc_pct": p,
            "pp_tps": 3000.0,
            "ttft_ms": 1000.0,
            "dec_tps": 140.0,
            "vram_pct": 90.0,
            "swaps": 100,
            "cpu_ms_tok": 0.0,
            "route_ms_tok": 0.2,
            "wall_s": 10.0,
        })
    return rows


class TestPrefixMetrics(unittest.TestCase):
    def test_common_prefix_len_edge_cases(self):
        a = [1, 2, 3, 4]
        self.assertEqual(AB.common_prefix_len(a, [1, 2, 3, 4]), 4)
        self.assertEqual(AB.common_prefix_len(a, [9, 2, 3, 4]), 0)
        self.assertEqual(AB.common_prefix_len(a, [1, 2, 9, 4]), 2)
        self.assertEqual(AB.common_prefix_len(a, [1, 2]), 2)
        self.assertEqual(AB.common_prefix_len([], []), 0)

    def test_pair_prefix_stats_within_10_and_cross_25(self):
        base = [
            _make_seq(256, 0),
            _make_seq(256, 0),
            _make_seq(100, 1),
            _make_seq(100, 2),
            _make_seq(200, 3),
        ]
        cand = [
            _make_seq(256, 0),
            _make_seq(256, 0),
            _make_seq(120, 4),
            _make_seq(120, 5),
            _make_seq(210, 6),
        ]
        wb = AB.pair_prefix_stats(base, None, expected_len=256)
        wc = AB.pair_prefix_stats(cand, None, expected_len=256)
        cr = AB.pair_prefix_stats(base, cand, expected_len=256)

        self.assertEqual(wb["n_pairs"], 10)
        self.assertEqual(wc["n_pairs"], 10)
        self.assertEqual(cr["n_pairs"], 25)
        self.assertEqual(wb["min_prefix"], 100)
        self.assertEqual(wb["exact_count"], 1)
        self.assertEqual(wb["exact_frac"], 0.1)
        self.assertEqual(cr["exact_count"], 4)  # 2 exact in base * 2 exact in cand
        self.assertEqual(cr["exact_frac"], 0.16)

    def test_pair_prefix_stats_insufficient_reps(self):
        wb = AB.pair_prefix_stats([[1, 2, 3]], None, expected_len=3)
        self.assertEqual(wb["n_pairs"], 0)
        self.assertIsNone(wb["median_prefix"])
        self.assertIsNone(wb["min_prefix"])
        self.assertIsNone(wb["exact_frac"])


class TestGate5PassRules(unittest.TestCase):
    def test_both_256_exact_passes(self):
        base = [_make_seq(256, 0) for _ in range(5)]
        rust = [_make_seq(256, 0) for _ in range(5)]
        res = AB.evaluate_gate5_cell("1k", "no_draft", base, rust, _mtp_rows([None] * 5), _mtp_rows([None] * 5))
        self.assertTrue(res["pass"])
        self.assertEqual(res["within_baseline"]["median_prefix"], 256)
        self.assertEqual(res["within_rust"]["median_prefix"], 256)
        self.assertEqual(res["cross"]["median_prefix"], 256)
        self.assertEqual(res["cross"]["exact_frac"], 1.0)

    def test_09x_threshold_pass_and_fail(self):
        # Construct within-C++ median = 100 (all 10 pairs = 100)
        # by giving 5 sequences diverging at 100 with distinct tokens.
        base = [_make_seq(100, i) for i in range(5)]
        # Rust within-median = 90 (exactly 0.9 * 100), and cross = 90 (all diverge at 90 vs base) -> PASS
        rust_pass = [_make_seq(90, i + 10) for i in range(5)]
        r_pass = AB.evaluate_gate5_cell("4k", "no_draft", base, rust_pass, _mtp_rows([None] * 5), _mtp_rows([None] * 5))
        self.assertTrue(r_pass["pass"], r_pass["reasons"])

        # Rust within-median = 89 (< 0.9 * 100) -> FAIL rule 1 and rule 2
        rust_fail = [_make_seq(89, i + 20) for i in range(5)]
        r_fail = AB.evaluate_gate5_cell("4k", "no_draft", base, rust_fail, _mtp_rows([None] * 5), _mtp_rows([None] * 5))
        self.assertFalse(r_fail["pass"])
        self.assertFalse(r_fail["rules"]["cross_prefix_ok"])
        self.assertFalse(r_fail["rules"]["within_rust_prefix_ok"])

    def test_cross_only_fail_when_rust_is_self_consistent_but_diverges_early_from_cpp(self):
        base = [_make_seq(200, i) for i in range(5)]
        # Rust is identical to itself (within_rust med = 256 >= 0.9*200),
        # but differs from C++ at token 50 (cross med = 50 < 0.9*200 = 180) -> FAIL
        rust = [_make_seq(50, 99) for _ in range(5)]
        res = AB.evaluate_gate5_cell("4k", "no_draft", base, rust, _mtp_rows([None] * 5), _mtp_rows([None] * 5))
        self.assertFalse(res["pass"])
        self.assertFalse(res["rules"]["cross_prefix_ok"])
        self.assertTrue(res["rules"]["within_rust_prefix_ok"])

    def test_mtp_acceptance_rule_in_range_and_within_2pts(self):
        base = [_make_seq(256, 0) for _ in range(5)]
        rust = [_make_seq(256, 0) for _ in range(5)]

        # Phase 4.3 16k MTP example: Rust median 77.9%, C++ median 80.0% [77.05 - 85.28]
        # Diff is 2.1 pts (>2), but 77.9 is INSIDE C++ range [77.05, 85.28] -> PASS
        cpp_rows = _mtp_rows([80.0, 80.0, 77.05, 85.28, 77.05])
        rust_rows_in_range = _mtp_rows([77.9, 77.47, 79.66, 80.0, 77.05])
        r1 = AB.evaluate_gate5_cell("16k", "mtp", base, rust, cpp_rows, rust_rows_in_range)
        self.assertTrue(r1["pass"], r1["reasons"])
        self.assertTrue(r1["rules"]["mtp_acc_ok"])

        # Outside C++ range [79.0, 81.0] (med 80.0), but within 2.0 pts (78.0) -> PASS
        cpp_narrow = _mtp_rows([79.0, 79.5, 80.0, 80.5, 81.0])
        rust_2pts = _mtp_rows([77.5, 78.0, 78.0, 78.2, 78.5])
        r2 = AB.evaluate_gate5_cell("16k", "mtp", base, rust, cpp_narrow, rust_2pts)
        self.assertTrue(r2["pass"], r2["reasons"])

        # Outside C++ range AND >2.0 pts from median (77.5 vs 80.0, diff=2.5) -> FAIL
        rust_bad = _mtp_rows([77.0, 77.5, 77.5, 77.8, 78.0])
        r3 = AB.evaluate_gate5_cell("16k", "mtp", base, rust, cpp_narrow, rust_bad)
        self.assertFalse(r3["pass"])
        self.assertFalse(r3["rules"]["mtp_acc_ok"])

    def test_mtp_missing_acceptance_fails(self):
        base = [_make_seq(256, 0) for _ in range(5)]
        rust = [_make_seq(256, 0) for _ in range(5)]
        r = AB.evaluate_gate5_cell("1k", "mtp", base, rust, _mtp_rows([80.0] * 5), _mtp_rows([None] * 5))
        self.assertFalse(r["pass"])
        self.assertFalse(r["rules"]["mtp_acc_ok"])

    def test_single_rep_fails_gracefully(self):
        r = AB.evaluate_gate5_cell("1k", "no_draft", [_make_seq(256, 0)], [_make_seq(256, 0)], _mtp_rows([None]), _mtp_rows([None]))
        self.assertFalse(r["pass"])
        self.assertIn("insufficient reps", r["reasons"][0])


class TestTopProbsAndBaselineRustMode(unittest.TestCase):
    def test_top_probs_parsing_and_histogram(self):
        stderr = (
            "strata-poly: engine=rust\n"
            "top 100:0.501000 200:0.499000\n"
            "top 42:0.999000 43:1.0e-05\n"
            "top 7:1.0 8:0.0\n"
        )
        steps = AB.parse_top_probs_lines(stderr)
        self.assertEqual(len(steps), 3)
        m0 = AB.logit_margin_from_top2(steps[0])
        m1 = AB.logit_margin_from_top2(steps[1])
        m2 = AB.logit_margin_from_top2(steps[2])
        self.assertAlmostEqual(m0, math.log(0.501 / 0.499), places=5)
        self.assertGreater(m1, 10.0)
        self.assertTrue(math.isinf(m2))
        hist = AB.build_margin_histogram([0.0005, m0, 0.03, 0.08, 0.25, m1, m2])
        self.assertEqual(hist["[0, 0.001)"], 1)
        self.assertEqual(hist["[0.001, 0.01)"], 1)
        self.assertEqual(hist["[0.01, 0.05)"], 1)
        self.assertEqual(hist["[0.05, 0.1)"], 1)
        self.assertEqual(hist["[0.1, 0.5)"], 1)
        self.assertEqual(hist["[0.5, inf)"], 2)

    def test_validate_parity_case_baseline_rust_mode(self):
        rec_base = {
            "startup_engine": "rust",
            "cached_experts": 6469,
            "total_experts": 10240,
            "vram_free_mib": 509,
            "acc_ok": 10,
            "acc_tot": 20,
        }
        rec_new = dict(rec_base)
        toks = ",".join(str(i) for i in range(128))
        entry, err = AB.validate_parity_case(
            "gpu_4k_mtp_w8",
            rec_base,
            toks,
            rec_new,
            toks,
            128,
            True,
            True,
            {"STRATA_FREEZE_EXPERTS": "1"},
            expected_base_engine="rust",
        )
        self.assertIsNone(err)
        self.assertTrue(entry["exact"])
        self.assertTrue(entry["startup_ok"])


class TestMainEndToEndMocked(unittest.TestCase):
    def _run_mocked_main(self, argv: list[str], live_rust_seq: list[int], base_engine: str = "cpp") -> tuple[int, dict]:
        class FakeTok:
            @classmethod
            def from_gguf(cls, _path):
                return cls()

        def fake_build_prompt(_tk, _depth, out_path):
            Path(out_path).write_text("1,2,3\n", encoding="utf-8")

        def fake_verify_banner(_bin, exp_eng):
            return f"strata-poly engine={exp_eng} version=test"

        follow_seq = [10 + i for i in range(256)]

        def fake_run_engine_with_stderr(bin_path, exp_eng, cmd_args, env_extra=None):
            is_parity = env_extra and env_extra.get("STRATA_FREEZE_EXPERTS") == "1"
            is_follow = "--follow" in cmd_args
            max_new = 128 if is_parity else 256
            if is_parity:
                toks = [500 + i for i in range(max_new)]
            elif is_follow:
                toks = follow_seq
            elif "new_rust" in bin_path:
                toks = live_rust_seq
            else:
                toks = follow_seq

            is_gpu = "--no-gpu-experts" not in cmd_args
            rec = {
                "engine": exp_eng,
                "startup_engine": exp_eng,
                "cached_experts": 6469 if is_gpu else 0,
                "total_experts": 10240,
                "vram_free_mib": 509 if is_gpu else 11859,
                "prompt_tokens": 1024,
                "pp_tps": 3000.0,
                "ttft_ms": 341.3,
                "gen_tokens": max_new,
                "dec_tps": 140.0,
                "vram_pct": 91.0,
                "cpu_ms_tok": 0.0,
                "route_ms_tok": 0.2,
                "swaps": 100,
                "acc_ok": 80 if "--no-draft" not in cmd_args else 0,
                "acc_tot": 100 if "--no-draft" not in cmd_args else 0,
                "acc_pct": 80.0 if "--no-draft" not in cmd_args else None,
                "wall_s": 1.0,
                "env_overrides": dict(env_extra or {}),
            }
            return rec, ",".join(str(t) for t in toks), f"strata-poly: engine={exp_eng}\n"

        with (
            mock.patch.object(AB.B.Tokenizer, "from_gguf", FakeTok.from_gguf),
            mock.patch.object(AB.B, "build_real_prompt", fake_build_prompt),
            mock.patch.object(AB, "verify_version_banner", fake_verify_banner),
            mock.patch.object(AB, "run_engine_with_stderr", fake_run_engine_with_stderr),
            mock.patch.object(AB, "query_gpu_telemetry", return_value=None),
        ):
            rc = AB.main(argv)

        out_idx = argv.index("--out-json") + 1
        data = json.loads(Path(argv[out_idx]).read_text(encoding="utf-8"))
        return rc, data

    def test_default_flags_and_gate5_pass_baseline_rust(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "out.json"
            argv = [
                "--baseline-rust-bin", "main_rust.exe",
                "--rust-bin", "new_rust.exe",
                "--depths", "1k",
                "--warmup", "0",
                "--out-json", str(out_json),
            ]
            rc, data = self._run_mocked_main(argv, live_rust_seq=[10 + i for i in range(256)], base_engine="rust")
            self.assertEqual(rc, 0)
            self.assertEqual(data["reps"], 5)
            self.assertEqual(data["baseline_engine"], "rust")
            self.assertEqual(data["baseline_label"], "baseline_rust")
            self.assertEqual(len(data["parity"]), 9)
            # Gate 4 keeps tokens in raw rows
            self.assertEqual(len(data["perf"]["1k"]["no_draft"]["rust"]["raw"][0]["tokens"]), 256)
            self.assertEqual(len(data["perf"]["1k"]["mtp"]["baseline_rust"]["raw"]), 5)
            # Gate 5 enabled by default and passed
            self.assertTrue(data["gate5"]["enabled"])
            self.assertTrue(data["gate5"]["pass"])
            self.assertEqual(data["gate5"]["cells"]["1k"]["mtp"]["cross"]["n_pairs"], 25)
            self.assertEqual(data["gate5"]["cells"]["1k"]["mtp"]["within_baseline"]["n_pairs"], 10)
            self.assertEqual(data["gate5"]["cells"]["1k"]["mtp"]["within_rust"]["n_pairs"], 10)

    def test_gate5_failure_returns_nonzero_and_writes_json(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "fail.json"
            argv = [
                "--rust-bin", "new_rust.exe",
                "--depths", "1k",
                "--warmup", "0",
                "--skip-parity",
                "--skip-perf",
                "--out-json", str(out_json),
            ]
            # Rust diverges at index 5 while C++ is 256 identical -> Gate 5 MUST fail
            rc, data = self._run_mocked_main(argv, live_rust_seq=_make_seq(5, 77, total=256))
            self.assertEqual(rc, 1)
            self.assertFalse(data["gate5"]["pass"])
            self.assertFalse(data["gate5"]["cells"]["1k"]["no_draft"]["pass"])

    def test_gate5_top_probs_stretch_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "top_probs.json"
            argv = [
                "--rust-bin", "new_rust.exe",
                "--depths", "1k",
                "--warmup", "0",
                "--skip-parity",
                "--skip-perf",
                "--gate5-top-probs",
                "--gate5-near-tie-nat", "0",
                "--out-json", str(out_json),
            ]

            class FakeTok:
                @classmethod
                def from_gguf(cls, _path):
                    return cls()

            def fake_build_prompt(_tk, _depth, out_path):
                Path(out_path).write_text("1,2,3\n", encoding="utf-8")

            def fake_verify_banner(_bin, exp_eng):
                return f"strata-poly engine={exp_eng} version=test"

            def fake_run_engine_with_stderr(bin_path, exp_eng, cmd_args, env_extra=None):
                toks = _make_seq(10, 77, total=256) if "new_rust" in bin_path else _make_seq(256, 0, total=256)
                if "--top-probs" in cmd_args:
                    stderr = "strata-poly: engine=" + exp_eng + "\n" + "\n".join(
                        "top 100:0.505000 200:0.495000" for _ in range(11)
                    )
                    toks = toks[:11]
                else:
                    stderr = f"strata-poly: engine={exp_eng}\n"
                rec = {
                    "engine": exp_eng,
                    "startup_engine": exp_eng,
                    "cached_experts": 6469,
                    "total_experts": 10240,
                    "vram_free_mib": 509,
                    "prompt_tokens": 1024,
                    "pp_tps": 3000.0,
                    "ttft_ms": 341.3,
                    "gen_tokens": len(toks),
                    "dec_tps": 140.0,
                    "vram_pct": 91.0,
                    "cpu_ms_tok": 0.0,
                    "route_ms_tok": 0.2,
                    "swaps": 100,
                    "acc_ok": 80,
                    "acc_tot": 100,
                    "acc_pct": 80.0 if "--no-draft" not in cmd_args else None,
                    "wall_s": 1.0,
                    "env_overrides": {},
                }
                return rec, ",".join(str(t) for t in toks), stderr

            with (
                mock.patch.object(AB.B.Tokenizer, "from_gguf", FakeTok.from_gguf),
                mock.patch.object(AB.B, "build_real_prompt", fake_build_prompt),
                mock.patch.object(AB, "verify_version_banner", fake_verify_banner),
                mock.patch.object(AB, "run_engine_with_stderr", fake_run_engine_with_stderr),
                mock.patch.object(AB, "query_gpu_telemetry", return_value=None),
            ):
                rc = AB.main(argv)
            self.assertEqual(rc, 1)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("top_probs_histogram", data["gate5"])
            self.assertEqual(data["gate5"]["top_probs_histogram"]["[0.01, 0.05)"], 4)

    def test_no_gate5_and_default_out_json_under_phase44(self):
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "skip_g5.json"
            rc, data = self._run_mocked_main(
                ["--depths", "1k", "--warmup", "0", "--skip-parity", "--skip-perf", "--no-gate5", "--out-json", str(out_json)],
                live_rust_seq=[10 + i for i in range(256)],
            )
            self.assertEqual(rc, 0)
            self.assertFalse(data["gate5"]["enabled"])

        # Verify argparse default --out-json points under runs/phase4.4
        with tempfile.TemporaryDirectory() as td:
            # Capture defaults without touching real runs/phase4.4 by checking parser via main([]) failure/help or inspect
            src = (ROOT / "tools" / "ab_cpp_vs_rust_engine.py").read_text(encoding="utf-8")
            self.assertIn('"runs" / "phase4.4"', src)


class TestGate5CalibrationAndPinnedCap(unittest.TestCase):
    def test_near_tie_passes_when_gap_below_threshold_and_records_json(self):
        base = [_make_seq(200, i) for i in range(5)]
        rust = [_make_seq(4, 99) for _ in range(5)]
        res = AB.evaluate_gate5_cell("4k", "mtp", base, rust, _mtp_rows([80.0] * 5), _mtp_rows([80.5] * 5))
        self.assertFalse(res["pass"])
        probes = [{"cell": "4k_mtp", "engine": "cpp", "prefix": 4, "logit_margin": 0.0037}]
        AB.apply_near_tie_calibration(res, probes, near_tie_nat=0.05, base_label="cpp")
        self.assertTrue(res["pass"])
        self.assertTrue(res["near_tie"]["pass"])
        self.assertEqual(res["near_tie"]["step"], 4)
        self.assertAlmostEqual(res["near_tie"]["gap_nat"], 0.0037, places=5)

    def test_near_tie_fails_when_gap_at_or_above_threshold(self):
        base = [_make_seq(200, i) for i in range(5)]
        rust = [_make_seq(4, 99) for _ in range(5)]
        res = AB.evaluate_gate5_cell("4k", "no_draft", base, rust, _mtp_rows([None] * 5), _mtp_rows([None] * 5))
        probes = [{"cell": "4k_no_draft", "engine": "cpp", "prefix": 4, "logit_margin": 0.08}]
        AB.apply_near_tie_calibration(res, probes, near_tie_nat=0.05, base_label="cpp")
        self.assertFalse(res["pass"])
        self.assertFalse(res["near_tie"]["pass"])
        self.assertEqual(res["near_tie"]["step"], 4)
        self.assertAlmostEqual(res["near_tie"]["gap_nat"], 0.08, places=5)

    def test_near_tie_still_fails_when_mtp_acceptance_fails(self):
        base = [_make_seq(200, i) for i in range(5)]
        rust = [_make_seq(4, 99) for _ in range(5)]
        res = AB.evaluate_gate5_cell("4k", "mtp", base, rust, _mtp_rows([80.0] * 5), _mtp_rows([70.0] * 5))
        probes = [{"cell": "4k_mtp", "engine": "cpp", "prefix": 4, "logit_margin": 0.0037}]
        AB.apply_near_tie_calibration(res, probes, near_tie_nat=0.05, base_label="cpp")
        self.assertTrue(res["near_tie"]["pass"])
        self.assertFalse(res["rules"]["mtp_acc_ok"])
        self.assertFalse(res["pass"])

    def test_pinned_vram_cap_plumbing_default_and_disabled(self):
        seen_envs: list[dict[str, str]] = []

        class FakeTok:
            @classmethod
            def from_gguf(cls, _path):
                return cls()

        def fake_build_prompt(_tk, _depth, out_path):
            Path(out_path).write_text("1,2,3\n", encoding="utf-8")

        def fake_verify_banner(_bin, exp_eng):
            return f"strata-poly engine={exp_eng} version=test"

        def fake_run_engine_with_stderr(bin_path, exp_eng, cmd_args, env_extra=None):
            seen_envs.append(dict(env_extra or {}))
            toks = _make_seq(256, 0, total=256)
            rec = {
                "engine": exp_eng,
                "startup_engine": exp_eng,
                "cached_experts": 6302,
                "total_experts": 10240,
                "vram_free_mib": 479,
                "prompt_tokens": 1024,
                "pp_tps": 3000.0,
                "ttft_ms": 341.3,
                "gen_tokens": 256,
                "dec_tps": 140.0,
                "vram_pct": 91.0,
                "cpu_ms_tok": 0.0,
                "route_ms_tok": 0.2,
                "swaps": 100,
                "acc_ok": 80,
                "acc_tot": 100,
                "acc_pct": 80.0 if "--no-draft" not in cmd_args else None,
                "wall_s": 1.0,
                "env_overrides": dict(env_extra or {}),
            }
            return rec, ",".join(str(t) for t in toks), f"strata-poly: engine={exp_eng}\n"

        with tempfile.TemporaryDirectory() as td:
            out_pinned = Path(td) / "pinned.json"
            with (
                mock.patch.object(AB.B.Tokenizer, "from_gguf", FakeTok.from_gguf),
                mock.patch.object(AB.B, "build_real_prompt", fake_build_prompt),
                mock.patch.object(AB, "verify_version_banner", fake_verify_banner),
                mock.patch.object(AB, "run_engine_with_stderr", fake_run_engine_with_stderr),
                mock.patch.object(AB, "query_gpu_telemetry", return_value=None),
            ):
                rc = AB.main(["--depths", "1k", "--reps", "2", "--warmup", "0", "--skip-parity", "--out-json", str(out_pinned)])
            self.assertEqual(rc, 0)
            data = json.loads(out_pinned.read_text(encoding="utf-8"))
            self.assertEqual(data["vram_cap_mib"], AB.DEFAULT_VRAM_CAP_MIB)
            self.assertTrue(all(e.get("STRATA_VRAM_CAP_MIB") == str(AB.DEFAULT_VRAM_CAP_MIB) for e in seen_envs))

            seen_envs.clear()
            out_uncapped = Path(td) / "uncapped.json"
            with (
                mock.patch.object(AB.B.Tokenizer, "from_gguf", FakeTok.from_gguf),
                mock.patch.object(AB.B, "build_real_prompt", fake_build_prompt),
                mock.patch.object(AB, "verify_version_banner", fake_verify_banner),
                mock.patch.object(AB, "run_engine_with_stderr", fake_run_engine_with_stderr),
                mock.patch.object(AB, "query_gpu_telemetry", return_value=None),
            ):
                rc2 = AB.main(["--depths", "1k", "--reps", "2", "--warmup", "0", "--skip-parity", "--vram-cap-mib", "0", "--out-json", str(out_uncapped)])
            self.assertEqual(rc2, 0)
            data2 = json.loads(out_uncapped.read_text(encoding="utf-8"))
            self.assertIsNone(data2["vram_cap_mib"])
            self.assertTrue(all("STRATA_VRAM_CAP_MIB" not in e for e in seen_envs))


if __name__ == "__main__":
    unittest.main()
