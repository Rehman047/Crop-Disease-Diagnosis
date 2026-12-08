"""Phase 4B numerics on toy data: temperature, ECE, the calibration/check split, the 'not sure' rule, the high-cost bias,
ensembles + cost + selection rule v3, OOD metrics. No model, no images. Run: python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import yaml

from src.calibrate import calibration_split, ece, fit_temperature, softmax
from src.ensemble import Candidate, build_candidates, combine, cost, feasible, member_probs, select_v3
from src.hc_adjust import apply_bias, choose_b, hc_report
from src.ood import auroc, fpr_at_tpr, ood_report
from src.selective import aurc, choose_tau, selective_ece, selective_metrics

RULES = yaml.safe_load(open("configs/final_plan_rules.yaml"))["final_plan_rules"]


class TestCalibration(unittest.TestCase):
    def test_recovers_a_known_temperature(self):
        rng = np.random.RandomState(0)
        z = rng.randn(20000, 6) * 3.0
        T0 = 2.5                                              # the "true" model is softmax(z / 2.5)
        p = softmax(z, T0)
        y = np.array([rng.choice(6, p=pi) for pi in p])
        self.assertAlmostEqual(fit_temperature(z, y), T0, delta=0.12)
        self.assertAlmostEqual(fit_temperature(z / T0, y), 1.0, delta=0.06)   # already calibrated -> T about 1

    def test_ece_of_a_perfectly_calibrated_toy_case_is_zero(self):
        probs = np.tile([0.8, 0.2], (100, 1))
        labels = np.array([0] * 80 + [1] * 20)               # right 80% of the time at confidence 0.8
        self.assertAlmostEqual(ece(probs, labels), 0.0, places=9)
        self.assertAlmostEqual(ece(probs, labels, adaptive=True), 0.0, places=9)
        self.assertAlmostEqual(ece(probs, np.zeros(100, int)), 0.2, places=9)   # always right at 0.8 -> gap 0.2

    def test_split_is_by_source_image_stratified_deterministic_and_order_free(self):
        paths = np.array([f"c{c}/{i}.jpg" for c in range(5) for i in range(40)])
        labels = np.repeat(np.arange(5), 40)
        m = calibration_split(paths, labels, 0, 0.5)
        self.assertEqual(m.sum(), 100)
        for c in range(5):
            self.assertEqual(m[labels == c].sum(), 20)       # stratified
        perm = np.random.RandomState(1).permutation(len(paths))
        m2 = calibration_split(paths[perm], labels[perm], 0, 0.5)
        self.assertTrue(np.array_equal(m2, m[perm]))         # independent of row order
        self.assertFalse(np.array_equal(m, calibration_split(paths, labels, 1, 0.5)))   # the seed matters
        # one source id appears once: the same mask is applied to the clean, dval and hval rows of that image,
        # so no image can be in both halves
        self.assertEqual(len(set(paths[m]) & set(paths[~m])), 0)


class TestSelective(unittest.TestCase):
    def test_tau_rule_and_monotonicity(self):
        rng = np.random.RandomState(0)
        score = rng.rand(2000)
        correct = rng.rand(2000) < (0.5 + 0.5 * score)        # higher score -> more often right
        t95, r1 = choose_tau(score, correct, 0.95)
        t98, r2 = choose_tau(score, correct, 0.98)
        self.assertEqual(r1, "accuracy_target")
        self.assertGreaterEqual(t98, t95)                      # a stricter target never lowers the threshold
        self.assertGreaterEqual(correct[score >= t95].mean(), 0.95)
        tau, rule = choose_tau(score, np.zeros(2000, bool), 0.98)   # unreachable -> coverage fallback
        self.assertEqual(rule, "coverage_fallback")
        self.assertAlmostEqual((score >= tau).mean(), 0.80, delta=0.01)

    def test_strict_metrics_count_an_abstention_as_a_miss(self):
        labels = np.array([0, 0, 1, 1]); preds = np.array([0, 0, 1, 0])
        ans = np.array([True, False, True, True])
        m = selective_metrics(labels, preds, ans, hc_idx=[0])
        self.assertAlmostEqual(m["coverage"], 0.75)
        self.assertAlmostEqual(m["strict_high_cost_recall"], 0.5)       # class 0: one of two answered right
        self.assertAlmostEqual(m["selective_accuracy"], 2 / 3)
        self.assertAlmostEqual(m["silent_miss_rate_high_cost"], 0.0)    # no high-cost image was answered wrongly
        self.assertAlmostEqual(m["abstain_rate_high_cost"], 0.5)

    def test_aurc_and_selective_ece_shapes(self):
        score = np.linspace(0, 1, 100)
        correct = score > 0.3
        self.assertLess(aurc(score, correct), aurc(1 - score, correct))   # a good score has lower risk-coverage area
        probs = np.tile([0.9, 0.1], (100, 1))
        out = selective_ece(probs, np.zeros(100, int), score)
        self.assertEqual(set(out), {1.0, 0.9, 0.8, 0.7})


class TestHighCost(unittest.TestCase):
    def test_documented_choice_on_toy_cases(self):
        # 3 classes, class 0 is high-cost; the model under-calls it: bias helps its recall
        probs = np.array([[0.40, 0.60, 0.0]] * 6 + [[0.1, 0.9, 0.0]] * 6 + [[0.0, 0.1, 0.9]] * 12)
        labels = np.array([0] * 6 + [1] * 6 + [2] * 12)
        b, table = choose_b(probs, labels, [0], [0, 0.25, 0.5, 1.0, 1.5, 2.0], 0.005)
        self.assertEqual(len(table), 6)
        self.assertEqual(b, 0.5)                                          # first b that wins the class-0 rows without losing F1 >0.005
        # a case where every bias costs F1 > 0.005 -> b = 0
        probs2 = np.array([[0.9, 0.1, 0.0]] * 10 + [[0.4, 0.6, 0.0]] * 10 + [[0.0, 0.0, 1.0]] * 10)
        labels2 = np.array([0] * 10 + [1] * 10 + [2] * 10)
        b2, _ = choose_b(probs2, labels2, [0], [0, 0.25, 0.5, 1.0, 1.5, 2.0], 0.005)
        self.assertEqual(b2, 0.0)
        self.assertTrue(np.allclose(apply_bias(probs, [0], 0.0), probs))
        self.assertAlmostEqual(apply_bias(probs, [0], 1.0).sum(1)[0], 1.0)
        self.assertEqual(hc_report(probs, labels, [0])["false_alarm_rate"], 0.0)


class TestEnsembleAndRule(unittest.TestCase):
    def test_probabilities_average_after_temperature_and_flip(self):
        a, b = np.array([[2.0, 0.0]]), np.array([[0.0, 2.0]])
        p = member_probs(a, b, 1.0, tta=True)
        self.assertTrue(np.allclose(p, [[0.5, 0.5]]))                      # plain and flip average
        self.assertTrue(np.allclose(member_probs(a, b, 1.0, tta=False), softmax(a)))
        self.assertTrue(np.allclose(combine([softmax(a), softmax(b)]), [[0.5, 0.5]]))

    def test_cost_sums_members_and_flip_doubles_latency(self):
        bench = {"r2": dict(params_m=4.7, cpu_ms=30.0), "r1a": dict(params_m=4.0, cpu_ms=25.0)}
        ens = Candidate("E", "ensemble", [[("r2", 1), ("r1a", 1)]], tta=False)
        c = cost(ens, bench)
        self.assertAlmostEqual(c["params_m"], 8.7)
        self.assertAlmostEqual(c["latency_ms"], 55.0)
        ens.tta = True
        self.assertAlmostEqual(cost(ens, bench)["latency_ms"], 110.0)       # two passes
        self.assertFalse(feasible(dict(params_m=8.7, latency_ms=110.0, clean_val_f1=0.99), RULES["feasibility"]))

    def test_candidates_drop_conditional_designs_that_are_missing(self):
        avail = {(d, s) for d in ["a1_image_text_full", "a0_image_only", "r1a_photometric_image", "r1b_bgmix_image", "r2_bgmix_fused",
                                  "q2_int8_a1_image_text_full", "e1_distill_mobilenet"] for s in (42, 123, 456)}
        cands, dropped = build_candidates(RULES, avail)
        names = {c.name for c in cands}
        self.assertIn("ENS_M+flip", names)
        self.assertIn("ENS_S_r2", names)
        self.assertNotIn("q2_int8_r2_bgmix_fused", names)
        self.assertIn("q2_int8_r2_bgmix_fused", dropped)                  # the failed/conditional INT8 design is dropped, not retried
        self.assertIn("ENS_S_r2_int8", dropped)

    def test_rule_v3_tolerance_latency_tie_break_and_sensitivity(self):
        def r(name, f1, ece_, lat, clean=0.99, params=5.0):
            return dict(name=name, check_f1=f1, check_ece=ece_, latency_ms=lat, params_m=params, clean_val_f1=clean)
        rows = [r("big", 0.990, 0.02, 90), r("fast", 0.9885, 0.03, 20), r("faster_but_worse", 0.980, 0.01, 10),
                r("bad_clean", 0.999, 0.01, 5, clean=0.5), r("too_slow", 0.995, 0.01, 150)]
        out = select_v3(rows, RULES)
        self.assertEqual(out["winner"], "fast")                           # within 0.002 of the best FEASIBLE (0.990), lowest latency
        self.assertEqual(select_v3(rows, RULES, tol=0.0)["winner"], "big")
        self.assertEqual(select_v3(rows, RULES, tol=0.02)["winner"], "faster_but_worse")
        self.assertEqual(out["best_clean_val"], "big")                    # reported for the record (first of the equal best)
        tie = [r("a", 0.99, 0.05, 20), r("b", 0.99, 0.01, 20)]
        self.assertEqual(select_v3(tie, RULES)["winner"], "b")            # tie on latency -> lower ECE


class TestOOD(unittest.TestCase):
    def test_auroc_and_fpr_on_toy_scores(self):
        self.assertEqual(auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])), 1.0)
        self.assertEqual(auroc(np.array([0.1, 0.2]), np.array([0.9, 0.8])), 0.0)
        self.assertAlmostEqual(auroc(np.array([0.5, 0.5]), np.array([0.5, 0.5])), 0.5)
        pos = np.linspace(0.5, 1, 101)
        self.assertEqual(fpr_at_tpr(pos, np.linspace(0, 0.4, 50)), 0.0)
        rep = ood_report(np.array([[9.0, 0, 0]] * 20), np.array([[0.1, 0.0, 0.1]] * 20), tau_max_softmax=0.8)
        self.assertEqual(rep["max_softmax"]["auroc"], 1.0)
        self.assertEqual(rep["rejected_at_own_tau"], 1.0)
        self.assertEqual(rep["id_rejected_at_own_tau"], 0.0)


if __name__ == "__main__":
    unittest.main()
