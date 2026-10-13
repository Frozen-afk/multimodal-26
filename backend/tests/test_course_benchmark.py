import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import course_benchmark
from course_benchmark import (
    DISTRIBUTION,
    PROFILES,
    DraftBatch,
    DraftExhausted,
    check_candidate,
    complete_review,
    draft,
    finality,
    freeze,
    frozen,
    location,
    review_sample,
    validate_cases,
)
from ragas_adapter import METRICS, aggregate

from app import llm

SOURCES = [{"filename": "textbook.pdf", "kind": "pdf", "sha256": "p"},
           {"filename": "slides.pptx", "kind": "pptx", "sha256": "s"},
           {"filename": "lecture.mp4", "kind": "video", "sha256": "v"}]


def dataset(profile="smoke30"):
    units = [{"id": 1, "filename": "textbook.pdf", "modality": "figure", "page": 2, "t_start": None},
             {"id": 2, "filename": "lecture.mp4", "modality": "transcript", "page": None, "t_start": 12}]
    rows = []
    for kind, count in PROFILES[profile]["distribution"].items():
        for _ in range(count):
            ids = [] if kind == "off_material" else [1, 2] if kind == "multi_source" else [1]
            rows.append({"id": f"q{len(rows)}", "type": kind, "question": f"A distinct question number {len(rows)}?",
                         "reference_answer": "A reviewed reference answer.", "unit_ids": ids,
                         "gold": [location(units[uid-1]) for uid in ids], "human_reviewed": True, "reviewed_by": "reviewer"})
    return rows, units


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_freeze_requires_review_and_valid_locations_and_refuses_modified_labels(tmp_path):
    rows, units = dataset()
    sources = SOURCES
    path = write(tmp_path / "cases.jsonl", rows)
    freeze(path, 1, sources, units)
    assert frozen(path, 1, sources, units)["human_reviewed"]
    with pytest.raises(ValueError, match="already frozen"):
        freeze(path, 2, sources, units)
    with pytest.raises(ValueError, match="source hashes"):
        frozen(path, 1, [{**s, "sha256": "changed"} for s in sources], units)
    rows[0]["human_reviewed"] = False
    with pytest.raises(ValueError, match="human review"):
        validate_cases(rows, units)
    rows[0]["human_reviewed"] = True
    rows[0]["gold"] = [{"source": "textbook.pdf", "page": 999}]
    with pytest.raises(ValueError, match="locations"):
        validate_cases(rows, units)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        frozen(path, 1, sources, units)


def test_ragas_failed_samples_are_reported_instead_of_becoming_zero_scores():
    result = aggregate([{"faithfulness": 0.8}, {"faithfulness": float("nan")}])
    assert result["faithfulness"] == {"value": 0.8, "ci95": [0.8, 0.8], "valid_samples": 1, "failed_samples": 1}
    assert result["context_recall"] == {"value": None, "ci95": None, "valid_samples": 0, "failed_samples": 2}


def test_bootstrap_intervals_cover_all_four_metrics_and_are_deterministic():
    scores = [dict.fromkeys(METRICS, v) for v in (0.2, 0.4, 0.6, 0.8, 1.0)] + [dict.fromkeys(METRICS)]
    first, second = aggregate(scores), aggregate(scores)
    assert first == second and set(first) == set(METRICS)
    for metric in first.values():
        low, high = metric["ci95"]
        assert metric["value"] == pytest.approx(0.6) and 0.2 <= low < 0.6 < high <= 1.0   # the failed sample is not a zero
        assert (metric["valid_samples"], metric["failed_samples"]) == (5, 1)


# --- drafting ---------------------------------------------------------------------------------------------------------

def course_units():
    units = []
    for n, (filename, modality) in enumerate([("textbook.pdf", "text"), ("textbook.pdf", "figure"), ("slides.pptx", "slide"),
                                              ("lecture.mp4", "transcript")] * 3, start=1):
        units.append({"id": n, "filename": filename, "modality": modality, "page": None if filename.endswith("mp4") else n,
                      "t_start": float(n), "text": "Gradient descent lowers the training loss with a learning rate of 0.1."})
    return units


def candidate(kind, n, unit_of):
    """A valid drafted candidate of the kind, built from the evidence pack the generator was shown."""
    figure = next((u["id"] for u in unit_of.values() if u["modality"] == "figure"), None)
    files = {u["filename"]: u["id"] for u in unit_of.values()}
    ids = {"off_material": [], "multi_source": list(files.values())[:2], "diagram": [figure]}.get(kind, [next(iter(unit_of))])
    return {"type": kind, "question": f"How does gradient descent change the training loss, variant {kind} {n}?",
            "reference_answer": "Gradient descent lowers the training loss; the learning rate is 0.1.", "unit_ids": ids}


def scripted(monkeypatch, reply):
    """Replace the model call. `reply(kind, needed, unit_of, call)` returns the raw candidates of one drafting call."""
    calls = []

    def fake(chat, *, model, messages, schema, mode, seed, label):
        prompt = messages[0]["content"]
        kind = prompt.split(" distinct ")[1].split(" ")[0]
        ids = {int(part.split("]")[0]) for part in prompt.split("Evidence:")[1].split("[U")[1:]}
        unit_of = {u["id"]: u for u in course_units() if u["id"] in ids}
        calls.append({"kind": kind, "seed": seed, "prompt": prompt, "needed": int(prompt.split(" ")[1])})
        result = reply(kind, calls[-1]["needed"], unit_of, calls[-1])
        if isinstance(result, Exception):
            raise result
        return DraftBatch(cases=result), None

    monkeypatch.setattr(llm, "structured_call", fake)
    return calls


def models(make_settings):
    return SimpleNamespace(chat_client=None, settings=make_settings())


@pytest.mark.parametrize("profile", ["smoke30", "final100"])
def test_draft_fills_the_exact_distribution_of_each_profile_with_unreviewed_cases(monkeypatch, make_settings, profile):
    counter = iter(range(10_000))
    calls = scripted(monkeypatch, lambda kind, needed, unit_of, call: [candidate(kind, next(counter), unit_of)
                                                                       for _ in range(needed)])
    rows = draft(models(make_settings), SOURCES, course_units(), profile)
    assert Counter(r["type"] for r in rows) == Counter(PROFILES[profile]["distribution"])
    assert all(not r["human_reviewed"] and not r["reviewed_by"] for r in rows)
    assert all(r["gold"] for r in rows if r["type"] != "off_material")
    assert len({c["seed"] for c in calls}) == len(calls)
    assert len(calls) == sum(-(-n // 5) for n in PROFILES[profile]["distribution"].values())   # no retry was needed


def test_draft_keeps_valid_candidates_and_retries_only_the_missing_slots(monkeypatch, make_settings):
    counter = iter(range(10_000))
    kept = {}

    def reply(kind, needed, unit_of, call):
        good = [candidate(kind, next(counter), unit_of) for _ in range(5)]
        if kind in kept:
            return good[:needed]
        kept[kind] = good[0]["question"]
        bad = {
            "direct": [{**good[1], "question": "  " + good[0]["question"].upper().replace(" ", "   ")},   # duplicate
                       {**good[2], "unit_ids": [999]},                                                    # invalid unit id
                       {**good[3], "unit_ids": ["U1"]},                                                   # malformed reference
                       {**good[4], "type": "numerical"}],                                                 # wrong category
            "multi_source": [{**good[1], "unit_ids": good[1]["unit_ids"][:1]},                             # one source only
                             {**good[2], "question": "Which unrelated topic appears nowhere, variant x?",
                              "reference_answer": "Nothing shared with any unit."}],                       # no useful evidence
            "diagram": [{**good[1], "unit_ids": [u for u, v in unit_of.items() if v["modality"] != "figure"][:1] or [999]}],
            "numerical": [{**good[1], "question": "Which quantity changes, variant none?", "reference_answer": "The loss."}],
            "off_material": [{**good[1], "unit_ids": [next(iter(unit_of))]}],
        }[kind]
        return [good[0], *bad]

    calls = scripted(monkeypatch, reply)
    rows = draft(models(make_settings), SOURCES, course_units())
    assert Counter(r["type"] for r in rows) == Counter(DISTRIBUTION)
    assert len({" ".join(r["question"].split()).casefold() for r in rows}) == 30
    direct = [c for c in calls if c["kind"] == "direct"]
    assert [c["needed"] for c in direct] == [5, 5, 4]              # the kept candidate is not requested again
    assert len({c["seed"] for c in calls}) == len(calls)            # every retry has a new seed
    assert kept["direct"] in direct[1]["prompt"].split("Rejected questions")[0]
    assert "variant direct 2" in direct[1]["prompt"].split("Rejected questions")[1].split("Evidence:")[0]
    assert all(r["question"] != "Which unrelated topic appears nowhere, variant x?" for r in rows)


def test_draft_recovers_from_an_unparsable_reply(monkeypatch, make_settings):
    counter = iter(range(10_000))
    calls = scripted(monkeypatch, lambda kind, needed, unit_of, call: llm.InvalidOutput("not JSON") if call["seed"] == 0
                     else [candidate(kind, next(counter), unit_of) for _ in range(needed)])
    assert len(draft(models(make_settings), SOURCES, course_units())) == 30
    assert [c["needed"] for c in calls[:2]] == [5, 5]


def test_draft_exhaustion_reports_category_missing_attempts_and_reasons(monkeypatch, make_settings):
    calls = scripted(monkeypatch, lambda kind, needed, unit_of, call: [candidate(kind, 0, unit_of) for _ in range(needed)])
    with pytest.raises(DraftExhausted) as error:
        draft(models(make_settings), SOURCES, course_units())
    assert (error.value.category, error.value.missing, error.value.attempts) == ("direct", 9, 5)
    assert error.value.rejections == {"duplicate question": 24}
    assert "direct" in str(error.value) and "never reduced" in str(error.value)
    assert len(calls) == 5                                         # bounded; no later category was drafted


SECRET = "zebra quokka"   # stands for candidate content; the unit text and the valid candidates all say "gradient"
MALFORMED = "malformed reference (fields: question, reference_answer, type, unit_ids; "


def leaks(text):
    return [word for word in (SECRET, "gradient") if word in text.casefold()]


def test_candidate_check_accepts_a_valid_numerical_case_and_explains_each_rejection_without_content():
    unit_of = {u["id"]: u for u in course_units()}
    good = candidate("numerical", 0, unit_of)
    item, reason = check_candidate(good, "numerical", unit_of, set())
    assert reason == "" and (item.question, item.unit_ids) == (good["question"], good["unit_ids"])
    renamed = {k: v for k, v in good.items() if k != "reference_answer"} | {"answer": SECRET, f"{SECRET} key": SECRET}
    reasons = {name: check_candidate(raw, "numerical", unit_of, set())[1] for name, raw in {
        "number": {**good, "reference_answer": 0.1},
        "object": {**good, "reference_answer": {"formula": SECRET, "value": 0.1}},
        "prefixed": {**good, "unit_ids": [1, "U2"]},
        "scalar": {**good, "unit_ids": 1},
        "null": {**good, "question": None},
        "renamed": renamed,
        "unknown": {**good, "unit_ids": [1, 999]},
        "no units": {**good, "unit_ids": []},
        "no number": {**good, "question": "Which quantity changes here?", "reference_answer": "The training loss."},
        "unsupported": {**good, "question": f"What is the {SECRET} rate?", "reference_answer": f"The {SECRET} rate is 7."},
    }.items()}
    assert reasons == {
        "number": MALFORMED + "reference_answer: string_type)",
        "object": MALFORMED + "reference_answer: string_type)",
        "prefixed": MALFORMED + "unit_ids.1: int_parsing)",
        "scalar": MALFORMED + "unit_ids: list_type)",
        "null": MALFORMED + "question: string_type)",
        "renamed": "malformed reference (fields: <other>, answer, question, type, unit_ids; reference_answer: missing)",
        "unknown": "invalid unit id (unit_ids not in the supplied evidence: [999])",
        "no units": "malformed reference (unit_ids: empty)",
        "no number": "numerical question without a number",
        "unsupported": "numerical question without useful evidence in the cited units",
    }
    assert not leaks(" ".join(reasons.values()))


def test_numerical_draft_keeps_valid_candidates_and_retries_the_missing_slots_with_sanitized_reasons(
        monkeypatch, make_settings, caplog):
    counter = iter(range(10_000))

    def reply(kind, needed, unit_of, call):
        good = [candidate(kind, next(counter), unit_of) for _ in range(needed)]
        if kind != "numerical" or needed < 4:
            return good
        return [good[0], {**good[1], "reference_answer": 0.1}, {**good[2], "unit_ids": ["U1"]},
                {**good[3], "unit_ids": [999]}, good[0]]

    calls = scripted(monkeypatch, reply)
    rows = draft(models(make_settings), SOURCES, course_units())
    numerical = [c for c in calls if c["kind"] == "numerical"]
    assert [c["needed"] for c in numerical] == [4, 3]              # the count is not lowered; one slot was kept
    assert numerical[0]["seed"] != numerical[1]["seed"]
    assert [r["type"] for r in rows].count("numerical") == 4
    assert "variant numerical" in numerical[1]["prompt"].split("Rejected questions")[0].split("Accepted questions")[1]
    feedback = numerical[1]["prompt"].split("Rejection reasons")[1].split("Evidence:")[0]
    expected = [MALFORMED + "reference_answer: string_type)", MALFORMED + "unit_ids.0: int_parsing)",
                "invalid unit id (unit_ids not in the supplied evidence: [999])", "duplicate question"]
    assert all(reason in feedback for reason in expected) and not leaks(feedback)
    assert all(reason in caplog.text for reason in expected) and not leaks(caplog.text)
    assert '"unit_ids"' in numerical[0]["prompt"] and "array of integers" in numerical[0]["prompt"]


def test_numerical_exhaustion_reports_the_missing_count_and_sanitized_reasons(monkeypatch, make_settings, caplog):
    counter, kept = iter(range(10_000)), []

    def reply(kind, needed, unit_of, call):
        good = [candidate(kind, next(counter), unit_of) for _ in range(needed)]
        if kind != "numerical":
            return good
        bad = [{**c, "reference_answer": {"formula": SECRET, "value": 0.1}} for c in good]
        if kept:
            return bad
        kept.append(good[0])
        return [good[0], *bad[1:]]

    calls = scripted(monkeypatch, reply)
    with pytest.raises(DraftExhausted) as error:
        draft(models(make_settings), SOURCES, course_units())
    reason = MALFORMED + "reference_answer: string_type)"
    assert (error.value.category, error.value.missing, error.value.attempts) == ("numerical", 3, 4)
    assert [c["needed"] for c in calls if c["kind"] == "numerical"] == [4, 3, 3, 3]   # the kept case is never asked again
    assert error.value.rejections == {reason: 12}
    assert "still misses 3" in str(error.value) and reason in str(error.value) and "never reduced" in str(error.value)
    assert not leaks(str(error.value)) and not leaks(caplog.text) and reason in caplog.text


def test_draft_refuses_missing_evidence_before_calling_the_model(monkeypatch, make_settings):
    calls = scripted(monkeypatch, lambda kind, needed, unit_of, call: [])
    with pytest.raises(ValueError, match="no evidence for multi_source"):
        draft(models(make_settings), SOURCES, [u for u in course_units() if u["filename"] == "textbook.pdf"])
    with pytest.raises(ValueError, match="no evidence for diagram"):
        draft(models(make_settings), SOURCES, [u for u in course_units() if u["modality"] != "figure"], "final100")
    assert not calls


# --- profiles, validation and manifests -------------------------------------------------------------------------------

def test_profiles_have_an_exact_enforced_distribution_and_stay_separate(tmp_path):
    assert PROFILES["smoke30"]["distribution"] == {"direct": 10, "multi_source": 4, "diagram": 4, "numerical": 4, "off_material": 8}
    assert PROFILES["final100"]["distribution"] == {"direct": 30, "multi_source": 20, "diagram": 15, "numerical": 15,
                                                    "off_material": 20}
    assert PROFILES["final100"]["review_sample"] == {"direct": 9, "multi_source": 6, "diagram": 5, "numerical": 5,
                                                     "off_material": 5}
    rows, units = dataset("final100")
    path = write(tmp_path / "final.jsonl", rows)
    with pytest.raises(ValueError, match="distribution"):
        freeze(path, 1, SOURCES, units)                            # a 100-case set is not a smoke30 set
    with pytest.raises(ValueError, match="distribution"):
        freeze(write(tmp_path / "short.jsonl", rows[:-1]), 1, SOURCES, units, "final100")
    manifest = freeze(path, 1, SOURCES, units, "final100")
    assert manifest["profile"] == "final100" and manifest["distribution"] == PROFILES["final100"]["distribution"]
    assert manifest["sources"] == SOURCES and "commit" in manifest["git"] and len(manifest["dataset_sha256"]) == 64
    assert frozen(path, 1, SOURCES, units)["profile"] == "final100"
    with pytest.raises(ValueError, match="never mixed"):
        frozen(path, 1, SOURCES, units, "smoke30")


def test_a_legacy_30_case_manifest_is_smoke30_and_an_unknown_distribution_is_refused(tmp_path):
    rows, units = dataset()
    path = write(tmp_path / "cases.jsonl", rows)
    freeze(path, 1, SOURCES, units)
    manifest_path = path.with_suffix(".manifest.json")
    legacy = {k: v for k, v in json.loads(manifest_path.read_text()).items() if k not in ("profile", "git")}
    manifest_path.write_text(json.dumps(legacy))
    assert frozen(path, 1, SOURCES, units)["profile"] == "smoke30"
    assert freeze(path, 1, SOURCES, units) == legacy               # the legacy manifest is kept as written
    with pytest.raises(ValueError, match="never mixed"):
        frozen(path, 1, SOURCES, units, "final100")
    manifest_path.write_text(json.dumps({**legacy, "distribution": {**DISTRIBUTION, "direct": 9}}))
    with pytest.raises(ValueError, match="no benchmark profile"):
        frozen(path, 1, SOURCES, units)


def test_validation_checks_evidence_and_normalized_duplicates():
    rows, units = dataset()
    by_type = {r["type"]: i for i, r in enumerate(rows)}

    def broken(kind, **change):
        return [{**r, **change} if i == by_type[kind] else r for i, r in enumerate(rows)]

    one = {"unit_ids": [1], "gold": [location(units[0])]}
    with pytest.raises(ValueError, match="two source files"):
        validate_cases(broken("multi_source", **one), units)
    with pytest.raises(ValueError, match="indexed figure"):
        validate_cases(broken("diagram", unit_ids=[2], gold=[location(units[1])]), units)
    with pytest.raises(ValueError, match="no supporting locations"):
        validate_cases(broken("off_material", **one), units)
    with pytest.raises(ValueError, match="unknown or absent"):
        validate_cases(broken("direct", unit_ids=[77]), units)
    with pytest.raises(ValueError, match="distinct"):
        validate_cases(broken("direct", question="  a   DISTINCT question number 0? "), units)


# --- sampling, review and finality ------------------------------------------------------------------------------------

def result(profile="final100", **change):
    """A benchmark result that passes every finality check for final100."""
    rows, _ = dataset(profile)
    distribution = PROFILES[profile]["distribution"]
    covered = sum(distribution.values()) - distribution["off_material"]
    records = [{"id": r["id"], "type": r["type"], "question": r["question"], "answer_id": i, "claims": [], "citations": []}
               for i, r in enumerate(rows)]
    judge = {"model": "llama", "family": "llama", "shares_family_with": []}
    payload = {
        "profile": profile, "records": records, "citation_and_refusal": {},
        "dataset": {"course_id": 1, "profile": profile, "dataset_sha256": "d" * 64, "distribution": distribution,
                    "sources": SOURCES, "human_reviewed": True},
        "provenance": {"provider": "real", "git": {"commit": "abc", "dirty": False}, "judge": judge, "warnings": [],
                       "models": {r: {"name": r} for r in ("gen", "verify", "embed", "rerank")},
                       "thresholds": [{"id": 1, "name": "sufficiency", "value": 0.4, "method": "max_f1",
                                       "calibration_sha": "c" * 64, "n_samples": 51, "provisional": False}],
                       "provisional_thresholds_in_use": []},
        "ragas": {"framework_version": "0.2.15", "evaluator": {"name": "llama"}, "shares_family_with": [],
                  "metrics": {k: {"value": 0.7, "ci95": [0.6, 0.8], "valid_samples": covered, "failed_samples": 0}
                              for k in METRICS}},
        "human_review": [{"case_id": r["id"], "answer_id": r["answer_id"]} for r in review_sample(records, profile)],
        "human_review_summary": {"count": sum(PROFILES[profile]["review_sample"].values())},
    }
    payload.update(change)
    return payload


def test_review_sample_is_stratified_and_sized_by_the_profile():
    for profile, size in (("smoke30", 20), ("final100", 30)):
        records = result(profile)["records"]
        sample = review_sample(records, profile)
        assert len(sample) == size == sum(PROFILES[profile]["review_sample"].values())
        assert Counter(r["type"] for r in sample) == Counter(PROFILES[profile]["review_sample"])
        assert sample == review_sample(records, profile)
    assert PROFILES["smoke30"]["review_sample"] == {"direct": 8, "multi_source": 3, "diagram": 3, "numerical": 3, "off_material": 3}


def failed(payload):
    return {c["name"] for c in finality(payload)["checks"] if not c["ok"]}


def test_final100_is_final_only_when_every_gate_holds():
    good = result()
    status = finality(good)
    assert status["final"] and status["status"] == "FINAL" and status["label"] == "FINAL: YES" and not status["reasons"]
    prov, ragas, covered = good["provenance"], good["ragas"], 80

    assert failed(result(dataset={**good["dataset"], "human_reviewed": False})) == {"frozen_reviewed_dataset"}
    assert failed(result(records=good["records"][:-1])) == {"frozen_reviewed_dataset"}
    assert failed(result(provenance={**prov, "provider": "fake"})) == {"real_models"}
    assert failed(result(ragas=None)) == {"metrics_complete", "independent_judge"}
    one_failed = {**ragas["metrics"], "context_recall": {"value": 0.7, "valid_samples": covered - 1, "failed_samples": 1}}
    assert failed(result(ragas={**ragas, "metrics": one_failed})) == {"metrics_complete"}
    provisional = [{**prov["thresholds"][0], "method": "provisional", "provisional": True}]
    assert failed(result(provenance={**prov, "thresholds": provisional,
                                     "provisional_thresholds_in_use": ["sufficiency"]})) == {"calibrated_thresholds"}
    assert failed(result(provenance={**prov, "thresholds": []})) == {"calibrated_thresholds"}
    assert failed(result(provenance={**prov, "judge": None})) == {"independent_judge"}
    assert failed(result(provenance={**prov, "judge": {**prov["judge"], "shares_family_with": ["verify"]}})) == {"independent_judge"}
    assert failed(result(ragas={**ragas, "shares_family_with": ["verify"]})) == {"independent_judge"}
    assert failed(result(human_review_summary=None)) == {"human_answer_review"}
    assert finality(result(human_review_summary=None))["status"] == "PENDING human review of model answers"
    assert failed(result(human_review_summary={"count": 20})) == {"human_answer_review"}
    assert "uncommitted" in finality(result(provenance={**prov, "git": {"commit": "abc", "dirty": True}}))["warnings"][0]


def test_smoke30_is_never_final_even_with_every_other_gate_passing():
    status = finality(result("smoke30"))
    assert not status["final"] and status["label"] == "FINAL: NO" and status["status"].startswith("NON-FINAL smoke30")
    assert [c["name"] for c in status["checks"] if not c["ok"]] == ["final_profile"]
    legacy = result("smoke30")
    legacy["dataset"].pop("profile")                               # a result written before profiles existed
    assert failed(legacy) == {"final_profile"}


@pytest.mark.parametrize(("profile", "size", "final"), [("smoke30", 20, False), ("final100", 30, True)])
def test_review_completion_uses_the_profile_sample_and_the_same_finality_decision(tmp_path, profile, size, final):
    payload = result(profile, human_review_summary=None)
    payload["status"] = finality(payload)
    assert not payload["status"]["final"]
    reviews = [{**r, "supported": i < size // 2, "usefulness_1_to_5": 2, "reviewer": "human"}
               for i, r in enumerate(payload["human_review"])]
    assert len(reviews) == size
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(payload))
    review = write(tmp_path / "review.jsonl", reviews)
    outputs = complete_review(result_path, review, tmp_path / "out")
    saved = json.loads(outputs[0].read_text())
    assert saved["human_review_summary"]["supported_rate"] == 0.5 and saved["human_review_summary"]["mean_usefulness"] == 2
    assert saved["status"]["final"] is final and saved["status"] == finality(saved)
    assert saved["profile"] == profile and saved["dataset"]["distribution"] == PROFILES[profile]["distribution"]
    assert saved["dataset"]["sources"] == SOURCES and saved["provenance"]["git"]["commit"] == "abc"
    assert saved["provenance"]["thresholds"][0]["calibration_sha"] and saved["ragas"]["shares_family_with"] == []
    assert saved["ragas"]["metrics"]["faithfulness"]["valid_samples"] == (80 if final else 22)
    text = outputs[1].read_text()
    assert f"profile `{profile}`" in text and saved["status"]["label"] in text and "human_answer_review" in text
    assert json.loads(result_path.read_text()) == payload           # the original report is preserved
    with pytest.raises(ValueError, match=f"original {size} selected"):
        complete_review(result_path, write(tmp_path / "short.jsonl", reviews[:-1]), tmp_path / "out")
    reviews[0]["supported"] = None
    with pytest.raises(ValueError, match="human support"):
        complete_review(result_path, write(review, reviews), tmp_path / "out")


def test_review_without_framework_metrics_stays_non_final(tmp_path):
    payload = result(ragas=None, human_review_summary=None)
    reviews = [{**r, "supported": True, "usefulness_1_to_5": 5, "reviewer": "human"} for r in payload["human_review"]]
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(payload))
    saved = json.loads(complete_review(result_path, write(tmp_path / "review.jsonl", reviews), tmp_path / "out")[0].read_text())
    assert not saved["status"]["final"] and saved["status"]["status"] == "PENDING incomplete evaluation"


def test_module_exports_used_by_the_pilot_are_kept():
    assert course_benchmark.location({"filename": "a.pdf", "page": 3, "t_start": None}) == {"source": "a.pdf", "page": 3}
    assert course_benchmark.DraftCases and course_benchmark.catalog


def test_run_threads_the_profile_and_reports_counts_intervals_and_categories(stack, seed, tmp_path, monkeypatch):
    import ragas_adapter

    cid, _, ids = seed(["Gradient descent minimises a loss by moving against its gradient."])
    rows, _ = dataset()
    path = write(tmp_path / "cases.jsonl", [{**r, "unit_ids": ids if r["unit_ids"] else []} for r in rows])
    manifest = {"course_id": cid, "profile": "smoke30", "dataset_sha256": "d" * 64, "distribution": DISTRIBUTION,
                "sources": SOURCES, "human_reviewed": True}
    seen = {}

    def frozen_stub(*args):   # one seeded PDF cannot hold figure and two-source evidence; freezing is tested above
        seen["profile"] = args[-1]
        return manifest

    def score(samples, settings):
        scores = [dict.fromkeys(METRICS, 0.5) for _ in samples]
        scores[0]["faithfulness"] = None                           # one failed judge call
        return {"framework_version": "test", "evaluator": settings.verify.model_dump(), "shares_family_with": ["verify"],
                "scores": scores, "metrics": aggregate(scores)}

    monkeypatch.setattr(course_benchmark, "frozen", frozen_stub)
    monkeypatch.setattr(ragas_adapter, "evaluate_samples", score)
    outputs = course_benchmark.run(stack.pool, stack.models, stack.settings, cid, path, tmp_path / "out", profile="smoke30")
    saved = json.loads(outputs[0].read_text())
    assert seen["profile"] == "smoke30" and saved["profile"] == "smoke30" and saved["dataset"] == manifest
    assert len(saved["records"]) == 30 and saved["ragas"]["off_material_excluded"] == 8
    faithfulness = saved["ragas"]["metrics"]["faithfulness"]
    assert (faithfulness["value"], faithfulness["valid_samples"], faithfulness["failed_samples"]) == (0.5, 21, 1)
    assert saved["ragas"]["metrics"]["context_recall"]["ci95"] == [0.5, 0.5]
    by_category = saved["ragas"]["by_category"]
    assert list(by_category) == ["direct", "multi_source", "diagram", "numerical"]
    assert (by_category["direct"]["faithfulness"]["valid_samples"], by_category["direct"]["faithfulness"]["failed_samples"]) == (9, 1)
    assert by_category["diagram"]["answer_relevancy"] == {"value": 0.5, "ci95": [0.5, 0.5], "valid_samples": 4, "failed_samples": 0}
    assert set(saved["citation_and_refusal_by_category"]) == set(DISTRIBUTION)
    assert not saved["status"]["final"] and saved["status"] == finality(saved)
    assert {"final_profile", "metrics_complete", "human_answer_review"} <= failed(saved)
    assert saved["provenance"]["seeds"] == {"bootstrap": 0, "n_boot": 1000} and "thresholds" in saved["provenance"]
    review = [json.loads(line) for line in outputs[0].with_suffix(".review.jsonl").read_text().splitlines()]
    assert len(review) == 20 and Counter(r["type"] for r in review) == Counter(PROFILES["smoke30"]["review_sample"])
    text = outputs[1].read_text()
    assert "FINAL: NO" in text and "profile `smoke30`" in text and "(9/1)" in text
