"""eval/simulate.py: the hidden student model and the metric helpers (pure); the policy comparison itself runs in test_slice5_demo."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import simulate as sim

CONCEPTS = [1, 2, 3, 4]
PREREQS = {2: [1], 3: [2], 4: [1, 3]}


def test_same_seed_same_student_and_seeds_differ():
    a = sim.sample_profile(10001, CONCEPTS, PREREQS, [7, 8, 9], 5)
    b = sim.sample_profile(10001, CONCEPTS, PREREQS, [7, 8, 9], 5)
    c = sim.sample_profile(10002, CONCEPTS, PREREQS, [7, 8, 9], 5)
    assert a == b and a.a0 != c.a0
    assert 0.05 <= a.eta <= 0.25 and 2 <= a.half_life <= 10 and len(a.days) == 4 and all(1 <= d <= 3 for d in a.days)
    assert len(a.misconceptions) <= 3 and a.misconceptions <= {7, 8, 9}


def test_ability_means_follow_the_prerequisites():
    # with a prerequisite chain the mean of a dependent is at most its prerequisites' mean + 0.5: over many seeds the dependent
    # is not higher on average than the prerequisite by more than that
    diffs = []
    for seed in range(300):
        p = sim.sample_profile(seed, CONCEPTS, {2: [1]}, [], 3)
        diffs.append(p.a0[2] - p.a0[1])
    assert sum(diffs) / len(diffs) <= 0.5 + 0.25           # cap 0.5 plus sampling noise of a mean of 300 differences


def test_probability_model_is_3pl_with_guessing_and_slip():
    prof = sim.sample_profile(1, [1], {}, [], 2)
    prof.a = {1: -30.0}
    assert sim.p_correct(prof, {1: 1.0}, "mcq", 5, 0.0) == pytest.approx(0.25 * (1 - sim.SLIP), abs=1e-6)      # floor = guessing
    assert sim.p_correct(prof, {1: 1.0}, "numeric", 5, 0.0) == pytest.approx(0.0, abs=1e-6)
    prof.a = {1: 30.0}
    assert sim.p_correct(prof, {1: 1.0}, "mcq", 5, 0.0) == pytest.approx(1 - sim.SLIP, abs=1e-6)             # ceiling = 1 - slip
    lo, hi = (sim.p_correct(sim.Profile(1, {1: a}, .1, 5, set(), [], {1: a}), {1: 1.0}, "mcq", 5, 0.0) for a in (-1.0, 1.0))
    assert lo < hi


def test_item_truth_is_a_property_of_the_item():
    assert sim.item_truth(12, 0.5) == sim.item_truth(12, 0.5) != sim.item_truth(13, 0.5)
    alpha, _b = sim.item_truth(12, 0.5)
    assert 0.7 <= alpha <= 1.5


def test_learning_and_forgetting():
    prof = sim.sample_profile(3, [1, 2], {}, [], 3)
    before = dict(prof.a)
    sim.learn(prof, {1: 1.0, 2: 1.0}, 0.2)
    assert prof.a[1] == pytest.approx(before[1] + prof.eta * 0.8 * 0.5)            # eta * (1 - P) * normalised weight
    gained = dict(prof.a)
    sim.forget(prof, prof.half_life)                                                # one half-life: half the gain is gone
    assert prof.a[1] == pytest.approx(prof.a0[1] + (gained[1] - prof.a0[1]) / 2)
    sim.forget(prof, 0)
    assert prof.a[1] == pytest.approx(prof.a0[1] + (gained[1] - prof.a0[1]) / 2)


def test_auc_rmse_and_calibration_curve():
    assert sim.auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert sim.auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert sim.auc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5                      # ties count half
    assert sim.auc([0.1, 0.2], [1, 1]) is None
    assert sim.rmse([1.0, 0.0], [1, 1]) == pytest.approx(0.5 ** 0.5) and sim.rmse([], []) is None
    curve = sim.calibration_curve([0.05, 0.05, 0.95, 1.0], [0, 1, 1, 1])
    assert curve[0]["n"] == 2 and curve[0]["observed"] == 0.5 and curve[9]["n"] == 2 and curve[9]["observed"] == 1.0
    assert curve[4]["n"] == 0 and curve[4]["observed"] is None


def test_baselines_pick_from_the_bank():
    import numpy as np
    qs = {i: {"difficulty_label": ("easy", "medium", "hard")[i % 3], "order": (i, i)} for i in range(1, 13)}
    bank = sim.Bank(qs, [])
    rng = np.random.default_rng(0)
    picks = sim.pick_random(bank, 20, rng)
    assert len(picks) == 20 and set(picks) <= set(qs)
    ptr: dict[str, int] = {}
    s0 = sim.pick_syllabus(bank, 3, 0, 3, ptr)                                       # session 0 of 3: easy, in syllabus order
    assert s0 == [3, 6, 9] and [qs[q]["difficulty_label"] for q in s0] == ["easy"] * 3
    s1 = sim.pick_syllabus(bank, 3, 1, 3, ptr)
    s2 = sim.pick_syllabus(bank, 3, 2, 3, ptr)
    assert {qs[q]["difficulty_label"] for q in s1} == {"medium"} and {qs[q]["difficulty_label"] for q in s2} == {"hard"}
    again = sim.pick_syllabus(bank, 3, 0, 3, ptr)                                     # the easy pool has 4 questions: wraps around
    assert again != s0 and len(again) == 3


def test_dev_and_heldout_seeds_are_disjoint_and_limited():
    assert set(sim.DEV_SEEDS).isdisjoint(sim.HELDOUT_SEEDS) and sim.HELDOUT_SEEDS[0] == 10000 and sim.HELDOUT_SEEDS[-1] == 10999
    with pytest.raises(sim.SimulationRefused):
        sim.run(None, None, None, 1, provider="fake", split="heldout", n_students=1001)
