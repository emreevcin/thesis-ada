"""Known-answer tests for the official-test confirmation analysis (synthetic data only; no test labels)."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.confirmation import analyze_confirmation as ac


def scored_rows(values):
    """Build a scored table from {(trial, condition, exposure, method, budget, regime, arm): accuracy}."""
    rows = []
    for (trial, condition, exposure, method, budget, regime, arm), acc in values.items():
        rows.append(dict(trial=trial, condition=condition, evaluated_condition=condition, exposure=exposure,
                         method=method, budget=budget, pool_size=ac.POOL_SIZE[condition],
                         regime=regime, arm=arm, target_accuracy=acc, target_loss=1 - acc))
    return pd.DataFrame(rows)


def summary(rows, contrast, **where):
    table = pd.DataFrame(rows)
    table = table[table["contrast"] == contrast]
    for key, value in where.items():
        table = table[table[key] == value]
    return table


class DesignTests(unittest.TestCase):
    def test_budgets_follow_the_pool_size(self):
        self.assertEqual(ac.budgets_for_pool(2500), [25, 125, 250, 500, 1000, 1500, 2000, 2500])
        self.assertEqual(ac.budgets_for_pool(700), [7, 35, 70, 140, 280, 420, 560, 700])
        self.assertEqual(ac.budgets_for_pool(2050), [21, 103, 205, 410, 820, 1230, 1640, 2050])

    def test_expected_runs_count_the_shared_full_pool_once(self):
        for pool in (2500, 700):
            rows = ac.expected_runs(1, "c", 0, pool)
            self.assertEqual(len(rows), 7 * 7 * 5 + 5)
            full = [r for r in rows if r["budget"] == pool]
            self.assertEqual({r["method"] for r in full}, {ac.FULL_POOL})
            self.assertEqual(len(full), 5)

    def test_condition_names_are_canonical(self):
        self.assertEqual(ac.canonical_condition("input_rho_1.0"), "input_rho_1")
        self.assertEqual(ac.canonical_condition("input_rho_0.0"), "input_rho_0")
        self.assertEqual(ac.canonical_condition("input_rho_0.6"), "input_rho_0.6")
        self.assertEqual(ac.canonical_condition("label_rare_5"), "label_rare_5")


class IntervalTests(unittest.TestCase):
    def test_known_student_t_interval(self):
        out = ac.student_t_interval([1.0, 2.0, 3.0])
        half = 4.302652729911275 / math.sqrt(3)
        self.assertEqual(out["n_pairs"], 3)
        self.assertAlmostEqual(out["mean"], 2.0)
        self.assertAlmostEqual(out["sd"], 1.0)
        self.assertAlmostEqual(out["ci_low"], 2.0 - half, places=9)
        self.assertAlmostEqual(out["ci_high"], 2.0 + half, places=9)

    def test_no_interval_below_two_pairs(self):
        self.assertEqual(ac.student_t_interval([0.5]),
                         dict(n_pairs=1, mean=0.5, sd=None, ci_low=None, ci_high=None))
        self.assertEqual(ac.student_t_interval([])["n_pairs"], 0)


class ContrastTests(unittest.TestCase):
    def setUp(self):
        values = {}
        for trial, shift in ((1, 0.0), (2, 0.02), (3, 0.04)):
            for regime, base in ((ac.SPA, 0.80), (ac.AO, 0.70)):
                values[(trial, "input_rho_1", 0, "random", 25, regime, "equal")] = base + shift
                values[(trial, "input_rho_1", 0, "entropy", 25, regime, "equal")] = base + shift + (0.05 if regime == ac.SPA else 0.02)
            for arm, extra in (("equal", 0.0), ("iw", 0.01), ("mis", 0.03), ("mis_split", 0.02)):
                values[(trial, "input_rho_1", 0, ac.FULL_POOL, 2500, ac.SPA, arm)] = 0.90 + shift + extra
                values[(trial, "input_rho_1", 10, ac.FULL_POOL, 2500, ac.SPA, arm)] = 0.91 + shift + 2 * extra
            values[(trial, "input_rho_1", 0, ac.FULL_POOL, 2500, ac.AO, "equal")] = 0.88 + shift
        self.values = values
        self.rows = ac.analyse(scored_rows(values))

    def test_rq1_gain_and_interaction(self):
        gain = summary(self.rows, f"RQ1 gain over random [{ac.SPA}]", method="entropy", budget=25)
        self.assertEqual(int(gain["n_pairs"].iloc[0]), 3)
        self.assertAlmostEqual(gain["mean"].iloc[0], 0.05)
        inter = summary(self.rows, "RQ1 regime interaction (SPA gain - AO gain)", method="entropy", budget=25)
        self.assertAlmostEqual(inter["mean"].iloc[0], 0.03)
        self.assertAlmostEqual(inter["sd"].iloc[0], 0.0, places=12)

    def test_no_acquisition_contrast_at_the_full_pool(self):
        table = pd.DataFrame(self.rows)
        rq1 = table[table["contrast"].str.startswith("RQ1")]
        self.assertFalse((rq1["budget"] == 2500).any())

    def test_full_pool_run_is_one_observation_per_seed(self):
        mis = summary(self.rows, "RQ2 mis-mis_split [SPA]", budget=2500, exposure=0)
        self.assertEqual(len(mis), 1)
        self.assertEqual(mis["method"].iloc[0], ac.FULL_POOL)
        self.assertEqual(int(mis["n_pairs"].iloc[0]), 3)
        self.assertAlmostEqual(mis["mean"].iloc[0], 0.01)

    def test_exposure_difference_of_contrasts(self):
        dd = summary(self.rows, "exposure k=10 minus k=0 of RQ2 mis-mis_split", budget=2500)
        self.assertEqual(int(dd["n_pairs"].iloc[0]), 3)
        self.assertAlmostEqual(dd["mean"].iloc[0], 0.01)   # (2*0.03-2*0.02) - (0.03-0.02)

    def test_regime_contrast_counts_full_pool_once(self):
        regime = summary(self.rows, "SPA - AO [equal]", budget=2500, exposure=0)
        self.assertEqual(len(regime), 1)
        self.assertAlmostEqual(regime["mean"].iloc[0], 0.02)

    def test_missing_run_removes_only_its_pairs(self):
        values = dict(self.values)
        del values[(3, "input_rho_1", 0, "random", 25, ac.SPA, "equal")]
        rows = ac.analyse(scored_rows(values))
        spa = summary(rows, f"RQ1 gain over random [{ac.SPA}]", method="entropy", budget=25)
        ao = summary(rows, f"RQ1 gain over random [{ac.AO}]", method="entropy", budget=25)
        self.assertEqual(int(spa["n_pairs"].iloc[0]), 2)
        self.assertEqual(int(ao["n_pairs"].iloc[0]), 3)
        inter = summary(rows, "RQ1 regime interaction (SPA gain - AO gain)", method="entropy", budget=25)
        self.assertEqual(int(inter["n_pairs"].iloc[0]), 2)


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, package, method, budget, regime, arm, status, logits=None):
        run_dir = ac.run_directory(package, method, budget, regime, arm)
        run_dir.mkdir(parents=True)
        if status == "completed":
            (run_dir / "complete.json").write_text(json.dumps(dict(full_update=dict(
                ess=10.0, ess_share=0.5, acquired_share=0.2, source_ess_share=0.6,
                acquired_ess_share=0.9, top1_share=0.01))))
            if logits is not None:
                np.savez(run_dir / "test_inventory_logits_step_0512.npz",
                         image_ids=np.arange(len(logits)), logits=logits)
        elif status == "failed":
            (run_dir / "failure.json").write_text(json.dumps(dict(error="nonfinite update loss")))
        return run_dir

    def test_status_diagnostics_and_hash(self):
        package = self.root / "trial_1_input_rho_0"
        logits = np.arange(10, dtype=np.float32).reshape(5, 2)
        self._run(package, "random", 25, ac.SPA, "mis", "completed", logits)
        self._run(package, "entropy", 25, ac.SPA, "mis", "failed")
        runs = ac.collect_runs([dict(trial=1, condition="input_rho_0.0", exposure=0, package_dir=str(package))],
                               with_hash=True)
        self.assertEqual(len(runs), 250)
        counts = runs["status"].value_counts().to_dict()
        self.assertEqual(counts, {"incomplete": 248, "completed": 1, "failed": 1})
        done = runs[runs["status"] == "completed"].iloc[0]
        self.assertAlmostEqual(done["alpha"], 0.2)
        self.assertAlmostEqual(done["ess_share"], 0.5)
        self.assertEqual(done["logits_sha256"], hashlib.sha256(logits.tobytes()).hexdigest())
        self.assertEqual(done["condition"], "input_rho_0")

    def test_scores_join_by_hash_and_respect_evaluated_conditions(self):
        package = self.root / "trial_1_input_rho_0"
        logits = np.ones((4, 5), dtype=np.float32)
        self._run(package, "random", 25, ac.SPA, "equal", "completed", logits)
        runs = ac.collect_runs([dict(trial=1, condition="input_rho_0", exposure=0, package_dir=str(package))],
                               with_hash=True)
        sha = hashlib.sha256(logits.tobytes()).hexdigest()
        scores = pd.DataFrame([dict(logits_sha256=sha, evaluated_condition=c, target_accuracy=a, target_loss=0.3)
                               for c, a in (("input_rho_0", 0.8), ("posterior_control", 0.8))])
        merged = ac.attach_scores(runs, scores)
        self.assertEqual(sorted(merged["evaluated_condition"]), ["input_rho_0", "posterior_control"])
        bad = scores.assign(evaluated_condition="input_rho_1")
        with self.assertRaises(ValueError):
            ac.attach_scores(runs, bad)

    def test_exposure_is_checked_against_the_manifest_hash(self):
        manifests = self.root / "design"
        for level, folder in ac.EXPOSURE_MANIFEST_DIRS.items():
            path = manifests / folder / "trial_7" / "split_ids.npz"
            path.parent.mkdir(parents=True)
            path.write_bytes(f"manifest-{level}".encode())
        runs_root = self.root / "runs"
        k10_sha = hashlib.sha256(b"manifest-10").hexdigest()
        for stage, name, sha in (("source_exposure", "trial_7_limited_k10_input_rho_1", k10_sha),
                                 ("stage_1", "trial_7_input_rho_1.0", hashlib.sha256(b"manifest-0").hexdigest())):
            folder = runs_root / stage / name
            folder.mkdir(parents=True)
            (folder / "metadata.json").write_text(json.dumps(dict(trial=7, condition="input_rho_1",
                                                                  source_manifest_sha256=sha)))
        found = {p["exposure"]: p["exposure_verified"] for p in ac.discover_packages(runs_root, manifests)}
        self.assertEqual(found, {0: True, 10: True})
        (runs_root / "source_exposure" / "trial_7_limited_k10_input_rho_1" / "metadata.json").write_text(
            json.dumps(dict(trial=7, condition="input_rho_1",
                            source_manifest_sha256=hashlib.sha256(b"manifest-20").hexdigest())))
        with self.assertRaises(ValueError):
            ac.discover_packages(runs_root, manifests)


if __name__ == "__main__":
    unittest.main()
