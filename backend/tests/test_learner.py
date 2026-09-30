"""Learner model (SPEC §9): pure rules, then the database layer (events, projection, replay, atomicity)."""

import math
from datetime import UTC, date, datetime, timedelta

import pytest
from conftest import concept_id, first_question, make_attempt, new_student

from app import learner
from app.learner import PARAMS_V1 as P
from app.learner import State, update

T0 = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)


def fresh(theta=0.0, var=1.0, n=0, h=2.0, last=None):
    return State(theta, var, n, h, last)


def test_params_v1_match_the_migration_seed(conn):
    assert learner.load_params(conn, 1) == P


def test_self_check_passes():
    learner._self_check()


# --- update -----------------------------------------------------------------------------------------------------------

def test_update_direction_follows_the_sign_of_y_minus_p():
    for y in (1.0, 0.0, 0.7, 0.2):
        up = update({1: fresh(0.3)}, {1: 1.0}, 0.0, 1.0, y, 1.0, P, T0)
        assert (up.states[1].theta - 0.3) * (y - up.p) > 0
        assert (0.0 - up.b) * (y - up.p) >= 0 or y == up.p          # b moves opposite: correct -> easier (b down)
    up = update({1: fresh()}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0)
    assert up.p == pytest.approx(0.5) and up.states[1].theta > 0 and up.b < 0
    down = update({1: fresh()}, {1: 1.0}, 0.0, 1.0, 0.0, 1.0, P, T0)
    assert down.states[1].theta < 0 and down.b > 0


def test_uncertainty_shrinks_with_evidence_down_to_the_floor():
    st, b, vb = fresh(), 0.0, 1.0
    last = st.var
    for i in range(60):
        up = update({1: st}, {1: 1.0}, b, vb, float(i % 2), 1.0, P, T0)
        st, b, vb = up.states[1], up.b, up.var_b
        assert st.var <= last + 1e-12 and st.var >= P["var_min"] - 1e-12
        last = st.var
    assert st.var == pytest.approx(P["var_min"], abs=0.02) and vb >= P["var_b_min"]


def test_multi_concept_blame_follows_weight_and_uncertainty():
    # equal uncertainty: the change splits by weight
    up = update({1: fresh(), 2: fresh()}, {1: 0.75, 2: 0.25}, 0.0, 1.0, 1.0, 1.0, P, T0)
    d1, d2 = up.states[1].theta, up.states[2].theta
    assert d1 / d2 == pytest.approx(3.0, rel=1e-6)
    # equal weight: the uncertain concept moves more than the well-known one
    up = update({1: fresh(var=1.0), 2: fresh(var=0.1)}, {1: 0.5, 2: 0.5}, 0.0, 1.0, 1.0, 1.0, P, T0)
    assert up.states[1].theta > 3 * up.states[2].theta > 0
    # the reweighting is exact: K_c is proportional to var_c * w_c
    up = update({1: fresh(var=0.8), 2: fresh(var=0.2)}, {1: 0.4, 2: 0.6}, 0.0, 1.0, 1.0, 1.0, P, T0)
    assert up.states[1].theta / up.states[2].theta == pytest.approx((0.8 * 0.4) / (0.2 * 0.6), rel=1e-6)
    assert up.evidence == {1: pytest.approx(0.4), 2: pytest.approx(0.6)}


def test_weaker_evidence_moves_every_concept_less():
    full = update({1: fresh()}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0)
    weak = update({1: fresh()}, {1: 1.0}, 0.0, 1.0, 1.0, P["s_short"], P, T0)
    assert 0 < weak.states[1].theta < full.states[1].theta
    assert weak.evidence[1] == pytest.approx(0.8) and learner.strength("short", P) == 0.8 and learner.strength("mcq", P) == 1.0


def test_theta_step_is_clamped():
    p = dict(P, delta_theta_max=0.05)
    up = update({1: fresh()}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, p, T0)
    assert up.states[1].theta == pytest.approx(0.05)


def test_score_weights_and_count():
    up = update({1: fresh(n=3)}, {1: 2.0}, 0.0, 1.0, 0.5, 1.0, P, T0)              # weights are normalised
    assert up.states[1].n == 4 and up.states[1].last == T0
    with pytest.raises(ValueError):
        update({1: fresh()}, {}, 0.0, 1.0, 1.0, 1.0, P, T0)


# --- forgetting ---------------------------------------------------------------------------------------------------------

def test_forgetting_decay_and_uncertainty_growth():
    st = State(1.5, 0.3, 4, 2.0, T0)
    assert learner.retention(2.0, T0, T0 + timedelta(days=2)) == pytest.approx(0.5)
    assert learner.retention(2.0, T0, T0) == 1.0 and learner.retention(2.0, None, T0) == 1.0
    assert learner.retention(2.0, None, T0, 0.5) == 0.5                              # R_first
    m_now, m_later = learner.mastery(st, P, T0), learner.mastery(st, P, T0 + timedelta(days=4))
    assert m_later < m_now
    assert learner.theta_eff(st, P, T0 + timedelta(days=2)) == pytest.approx(1.5 - 1.0 * 0.5)
    assert learner.grown_var(st, P, T0 + timedelta(days=10)) == pytest.approx(0.3 + 0.02 * 10)
    assert learner.grown_var(st, P, T0 + timedelta(days=1000)) == P["var0"]          # capped
    assert learner.grown_var(fresh(), P, T0 + timedelta(days=50)) == 1.0             # never practiced: no growth from `last`
    assert learner.confidence(State(0, 0.25, 0, 2, None), P) == pytest.approx(0.75)


def test_uncertainty_grows_before_an_update():
    old = State(0.0, 0.2, 5, 10.0, T0)
    late = update({1: old}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0 + timedelta(days=20))
    soon = update({1: old}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0 + timedelta(seconds=1))
    assert late.states[1].var > soon.states[1].var                                   # more doubt after a long gap
    assert late.states[1].theta - 0 > soon.states[1].theta - 0                       # and so a bigger step


# --- half-life ----------------------------------------------------------------------------------------------------------------

def test_half_life_step_is_bounded_and_spaced_practice_pays():
    base = State(0.0, 0.5, 3, 10.0, T0)
    massed = update({1: base}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0 + timedelta(seconds=1)).states[1].h
    spaced = update({1: base}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0 + timedelta(days=30)).states[1].h
    assert massed == pytest.approx(10.0, rel=0.01) and 10.0 < spaced <= 10.0 * 1.6    # massed practice barely helps
    forgot = update({1: base}, {1: 1.0}, 0.0, 1.0, 0.0, 1.0, P, T0 + timedelta(seconds=1)).states[1].h
    late_fail = update({1: base}, {1: 1.0}, 0.0, 1.0, 0.0, 1.0, P, T0 + timedelta(days=60)).states[1].h
    assert 7.0 - 1e-9 <= forgot < late_fail <= 10.0                                   # failing when R was high shrinks most
    for d in (0.001, 1, 10, 100):
        for y in (0, 0.3, 0.5, 0.9, 1):
            h = update({1: base}, {1: 1.0}, 0.0, 1.0, y, 1.0, P, T0 + timedelta(days=d)).states[1].h
            assert 0.7 * 10 - 1e-9 <= h <= 1.6 * 10 + 1e-9
    top = update({1: State(0, 1, 1, 59.0, T0)}, {1: 1.0}, 0, 1, 1.0, 1.0, P, T0 + timedelta(days=500)).states[1].h
    bottom = update({1: State(0, 1, 1, 1.0, T0)}, {1: 1.0}, 0, 1, 0.0, 1.0, P, T0).states[1].h
    assert top == P["h_max"] and bottom == P["h_min"]


def test_first_practice_uses_r_first():
    up = update({1: fresh(h=2.0)}, {1: 1.0}, 0.0, 1.0, 1.0, 1.0, P, T0)
    # y=1: ratio = 1 + a_up * 1 * 1 * (1 - R_first) = 1 + 0.6 * 0.5
    assert up.states[1].h == pytest.approx(2.0 * 1.3)
    fail = update({1: fresh(h=2.0)}, {1: 1.0}, 0.0, 1.0, 0.0, 1.0, P, T0)
    assert fail.states[1].h == pytest.approx(2.0 * (1 - 0.3 * 0.5))


# --- prior ---------------------------------------------------------------------------------------------------------------------

def test_cold_start_prior_rules():
    s, src = learner.prior([], None, P, T0)
    assert (s.theta, s.var, s.h, s.n, src) == (0.0, 1.0, 2.0, 0, "default")
    s, src = learner.prior([], 5, P, T0)
    assert (s.theta, s.var, src, s.self_rating) == (pytest.approx(1.5), pytest.approx(0.8), "self_rating", 5)
    assert learner.prior([], 1, P, T0)[0].theta == pytest.approx(-1.5) and learner.prior([], 3, P, T0)[0].theta == 0
    strong = State(2.0, 0.1, 6, 10.0, T0)          # confidence 0.9
    weak = State(-1.0, 0.8, 2, 10.0, T0)           # confidence 0.2
    s, src = learner.prior([strong, weak], 1, P, T0)
    expected = (0.9 * 2.0 + 0.2 * -1.0) / 1.1 - 0.5
    assert src == "prereq" and s.theta == pytest.approx(expected) and s.var == 1.0 and s.h == 2.0 and s.n == 0
    assert s.self_rating == 1                        # prerequisites win, the rating is still recorded
    untouched = State(3.0, 0.1, 0, 10.0, None)       # n = 0: does not count
    assert learner.prior([untouched], None, P, T0)[1] == "default"


# --- schedule --------------------------------------------------------------------------------------------------------------------

def test_due_date_and_schedule():
    st = State(0, 0.5, 3, 10.0, T0)
    assert learner.due_at(st) == T0 + timedelta(days=10 * math.log2(1 / 0.7))
    assert learner.due_at(fresh()) is None
    states = {1: State(0, .5, 3, 10.0, T0), 2: State(0, .5, 3, 2.0, T0), 3: State(-1, .5, 3, 2.0, T0)}
    order = [c for c, _ in learner.schedule(states, P, T0 + timedelta(days=1))]
    assert order == [3, 2, 1]                        # earliest due first, then lowest mastery
    spread = learner.schedule({i: State(0, .5, 1, 2.0, T0) for i in range(8)}, P, T0, date(2026, 3, 5), daily_minutes=8)
    days = sorted({d for _, d in spread})
    assert len(days) == 4 and max(sum(1 for _, d in spread if d == x) for x in days) <= 2      # 8 min / 4 = 2 per day


# --- database layer --------------------------------------------------------------------------------------------------------------

def setup_student(bankc, conn, name="s"):
    return new_student(conn, name), learner.load_params(conn, 1)


def test_observation_writes_events_projection_and_item_together(bankc, conn):
    sid, params = setup_student(bankc, conn)
    gd = concept_id(conn, bankc.cid, "gradient descent")
    q = first_question(conn, bankc.cid, "gradient descent")
    at = make_attempt(conn, sid, bankc.cid, q)
    obs = learner.apply_observation(conn, sid, at, q, {gd: 1.0}, 1.0, "mcq", 1, params, T0)
    conn.commit()
    ev = conn.execute("SELECT * FROM learner_events WHERE student_id = %s ORDER BY id", (sid,)).fetchall()
    assert [e["kind"] for e in ev] == ["prior", "observation"]
    assert ev[0]["before"] is None and ev[0]["after"]["prior_source"] == "default"
    o = ev[1]
    assert o["attempt_id"] == at and o["evidence_weight"] == 1.0 and o["params_version"] == 1
    assert o["before"]["theta"] == 0.0 and o["after"]["theta"] == obs.after[gd].theta > 0 and o["after"]["n_obs"] == 1
    assert o["after"]["inputs"]["question_id"] == q and o["after"]["inputs"]["b_before"] == 0.0 < 1
    row = conn.execute("SELECT * FROM student_concepts WHERE student_id = %s AND concept_id = %s", (sid, gd)).fetchone()
    assert row["theta"] == obs.after[gd].theta and row["last_event_id"] == o["id"] and row["last_practiced"] == T0
    qrow = conn.execute("SELECT b, b_var, b_n FROM questions WHERE id = %s", (q,)).fetchone()
    assert qrow["b"] == obs.b_after < 0.0 and qrow["b_n"] == 1 and qrow["b_var"] < 1.0
    assert learner.replay_mismatches(conn, sid) == []


def test_replay_reproduces_the_projection_exactly_after_many_changes(bankc, conn):
    sid, params = setup_student(bankc, conn)
    names = ["loss function", "gradient descent", "learning rate", "mean squared error"]
    now = T0
    for i in range(24):
        name = names[i % 4]
        q = first_question(conn, bankc.cid, name, "mcq", ["easy", "medium", "hard"][i % 3])
        at = make_attempt(conn, sid, bankc.cid, q)
        now += timedelta(hours=7 * (i % 5 + 1))
        learner.apply_observation(conn, sid, at, q, {concept_id(conn, bankc.cid, name): 1.0}, [1.0, 0.0, 0.5, 1.0][i % 4],
                                  "mcq" if i % 4 != 2 else "short", 1, params, now)
        if i % 6 == 0:
            learner.apply_passive(conn, sid, make_answer(conn, bankc), [concept_id(conn, bankc.cid, name)], 1, params, now)
    learner.set_self_ratings(conn, sid, {concept_id(conn, bankc.cid, "overfitting"): 2}, 1, params, now)
    conn.commit()
    states, last, problems = learner.replay(conn, sid)
    assert problems == [] and len(states) == 5
    assert learner.replay_mismatches(conn, sid) == []
    stored = {r["concept_id"]: r for r in conn.execute("SELECT * FROM student_concepts WHERE student_id = %s", (sid,))}
    for c, st in states.items():                                   # bit-for-bit, not approximately
        assert (stored[c]["theta"], stored[c]["theta_var"], stored[c]["half_life_days"], stored[c]["n_obs"],
                stored[c]["exposure"], stored[c]["last_practiced"], stored[c]["self_rating"]) == (
                st.theta, st.var, st.h, st.n, st.exposure, st.last, st.self_rating)
        assert stored[c]["last_event_id"] == last[c]
    # tampering with the projection is caught (events themselves cannot be edited: append-only)
    conn.execute("UPDATE student_concepts SET theta = theta + 1e-9 WHERE student_id = %s AND concept_id = %s",
                 (sid, concept_id(conn, bankc.cid, "gradient descent")))
    assert any("projection" in m for m in learner.replay_mismatches(conn, sid))
    conn.rollback()
    with pytest.raises(Exception, match="append-only"):
        conn.execute("UPDATE learner_events SET kind = 'prior' WHERE student_id = %s", (sid,))
    conn.rollback()


def make_answer(conn, stack) -> int:
    rid = conn.execute("INSERT INTO retrievals (course_id, query, scope, mode, embedding_model_id, sufficient)"
                       " VALUES (%s, 'q', '{}', 'vector', %s, true) RETURNING id",
                       (stack.cid, stack.models.model_id("embed"))).fetchone()["id"]
    return conn.execute("INSERT INTO answers (retrieval_id, outside_knowledge_enabled, refused) VALUES (%s, false, false)"
                        " RETURNING id", (rid,)).fetchone()["id"]


def test_passive_changes_only_exposure(bankc, conn):
    sid, params = setup_student(bankc, conn)
    gd = concept_id(conn, bankc.cid, "gradient descent")
    learner.ensure_states(conn, sid, [gd], 1, params, T0)
    before = learner.load_states(conn, sid, [gd])[gd]
    aid = make_answer(conn, bankc)
    for _ in range(3):
        learner.apply_passive(conn, sid, aid, [gd], 1, params, T0 + timedelta(days=9))
    conn.commit()
    after = learner.load_states(conn, sid, [gd])[gd]
    assert after.exposure == 3 and (after.theta, after.var, after.h, after.n, after.last) == (before.theta, before.var, before.h, before.n, before.last)
    kinds = [e["kind"] for e in conn.execute("SELECT kind FROM learner_events WHERE student_id = %s ORDER BY id", (sid,))]
    assert kinds == ["prior", "passive", "passive", "passive"]
    assert learner.replay_mismatches(conn, sid) == []


def test_prior_comes_from_practiced_prerequisites(bankc, conn):
    sid, params = setup_student(bankc, conn)
    loss, gd = concept_id(conn, bankc.cid, "loss function"), concept_id(conn, bankc.cid, "gradient descent")
    q = first_question(conn, bankc.cid, "loss function")
    learner.apply_observation(conn, sid, make_attempt(conn, sid, bankc.cid, q), q, {loss: 1.0}, 1.0, "mcq", 1, params, T0)
    theta_loss = learner.theta_eff(learner.load_states(conn, sid, [loss])[loss], params, T0)
    # read-only view and the row a first need would create agree
    virtual = learner.current_states(conn, sid, [gd], params, T0)[gd]
    assert virtual[1] is False and virtual[0].theta == pytest.approx(theta_loss - 0.5)
    learner.ensure_states(conn, sid, [gd], 1, params, T0)
    ev = conn.execute("SELECT * FROM learner_events WHERE student_id = %s AND concept_id = %s", (sid, gd)).fetchall()
    assert len(ev) == 1 and ev[0]["kind"] == "prior" and ev[0]["after"]["prior_source"] == "prereq"
    assert ev[0]["after"]["theta"] == pytest.approx(theta_loss - 0.5) and ev[0]["after"]["theta_var"] == 1.0


def test_self_rating_sets_prior_for_new_rows_and_only_records_on_existing(bankc, conn):
    sid, params = setup_student(bankc, conn)
    of, lr = concept_id(conn, bankc.cid, "overfitting"), concept_id(conn, bankc.cid, "learning rate")
    learner.ensure_states(conn, sid, [lr], 1, params, T0)
    learner.set_self_ratings(conn, sid, {of: 5, lr: 1}, 1, params, T0)
    st = learner.load_states(conn, sid, [of, lr])
    assert st[of].theta == pytest.approx(1.5) and st[of].var == pytest.approx(0.8) and st[of].self_rating == 5
    assert st[lr].theta == 0.0 and st[lr].self_rating == 1                # existing row: rating recorded, theta untouched
    kinds = [(e["concept_id"], e["kind"]) for e in conn.execute("SELECT * FROM learner_events WHERE student_id = %s ORDER BY id", (sid,))]
    assert kinds == [(lr, "prior"), (lr, "self_rating"), (of, "self_rating")]
    with pytest.raises(ValueError):
        learner.set_self_ratings(conn, sid, {of: 6}, 1, params, T0)
    conn.rollback()
    assert learner.replay_mismatches(conn, sid) == []


def test_learner_update_failure_leaves_nothing(bankc, conn, monkeypatch):
    sid, params = setup_student(bankc, conn)
    gd = concept_id(conn, bankc.cid, "gradient descent")
    lr = concept_id(conn, bankc.cid, "learning rate")
    q = first_question(conn, bankc.cid, "gradient descent")
    at = make_attempt(conn, sid, bankc.cid, q)
    conn.commit()
    real = learner._commit
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if kw.get("attempt_id") is not None:                 # the observation events, after the priors were written
            raise RuntimeError("disk full")
        return real(*a, **kw)
    monkeypatch.setattr(learner, "_commit", flaky)
    with pytest.raises(RuntimeError):
        learner.apply_observation(conn, sid, at, q, {gd: 0.5, lr: 0.5}, 1.0, "mcq", 1, params, T0)
    assert conn.execute("SELECT count(*) AS n FROM learner_events WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    assert conn.execute("SELECT count(*) AS n FROM student_concepts WHERE student_id = %s", (sid,)).fetchone()["n"] == 0
    assert conn.execute("SELECT b, b_n FROM questions WHERE id = %s", (q,)).fetchone() == {"b": 0.0, "b_n": 0}
    conn.rollback()
