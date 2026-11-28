"""Cost traces run outside the database write transaction, one at a time, and only for requests that need one."""

import base64
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from nexttransformer_gym.backend import Scheduler
from nexttransformer_gym.common import GymError
from test_gym import candidate_bytes, session

PROFILE = "research-fixture"


def submit(call, activation, key):
    package = base64.b64encode(candidate_bytes(activation)).decode()
    return call("submit_candidate", package_base64=package, idempotency_key=key)


def test_database_stays_writable_while_a_cost_is_traced(tmp_path, monkeypatch):
    service, _, call, candidate = session(tmp_path)
    started, release = threading.Event(), threading.Event()
    trace = service.backend.trace

    def held(*arguments):
        started.set()
        assert release.wait(60)
        return trace(*arguments)

    monkeypatch.setattr(service.backend, "trace", held)
    with ThreadPoolExecutor(max_workers=3) as pool:
        cost = pool.submit(
            call, "inspect_cost", candidate_id=candidate["id"], profile_id=PROFILE
        )
        try:
            assert started.wait(30)
            # Another request writes and the scheduler takes its turn while the trace is still running.
            other = pool.submit(submit, call, "tanh", "second").result(timeout=30)
            assert other["id"] != candidate["id"]
            assert pool.submit(Scheduler(service).work_once).result(timeout=30) is False
            assert not cost.done()
        finally:
            release.set()
        assert cost.result(timeout=120)["candidate_id"] == candidate["id"]


def test_cost_traces_run_one_at_a_time_and_equal_requests_share_one(
    tmp_path, monkeypatch
):
    service, _, call, candidate = session(tmp_path)
    other = submit(call, "tanh", "second")
    trace, guard = service.backend.trace, threading.Lock()
    seen = {"running": 0, "most": 0, "traces": 0}

    def counted(*arguments):
        with guard:
            seen["running"] += 1
            seen["traces"] += 1
            seen["most"] = max(seen["most"], seen["running"])
        try:
            time.sleep(0.2)
            return trace(*arguments)
        finally:
            with guard:
                seen["running"] -= 1

    monkeypatch.setattr(service.backend, "trace", counted)
    wanted = [candidate["id"], other["id"]] * 4
    with ThreadPoolExecutor(max_workers=len(wanted)) as pool:
        reports = list(
            pool.map(
                lambda cid: call("inspect_cost", candidate_id=cid, profile_id=PROFILE),
                wanted,
            )
        )
    assert seen == {"running": 0, "most": 1, "traces": 2}
    assert [r["candidate_id"] for r in reports] == wanted
    assert reports[:2] * 4 == reports


def test_rejected_and_replayed_requests_trace_nothing(tmp_path, monkeypatch):
    service, credentials, call, candidate = session(tmp_path)
    trace, traces = service.backend.trace, []

    def counted(*arguments):
        traces.append(arguments)
        return trace(*arguments)

    monkeypatch.setattr(service.backend, "trace", counted)
    request = {"candidate_id": candidate["id"], "profile_id": PROFILE}
    with pytest.raises(GymError, match="Invalid params"):
        call("inspect_cost", **request, unknown=1)
    with pytest.raises(GymError, match="Invalid params"):
        call("validate_candidate", **request)
    with pytest.raises(GymError, match="Unknown or unconfigured"):
        call("inspect_cost", candidate_id=candidate["id"], profile_id="absent")
    assert not traces

    job = call("validate_candidate", **request, idempotency_key="validate")
    assert len(traces) == 1
    # A retry returns the stored response even when the report is no longer cached.
    service.backend.cache.clear()
    assert call("validate_candidate", **request, idempotency_key="validate") == job

    sid = credentials["session_id"]
    with service.store.transaction() as db:
        state = service.store.get(db, sid, "session", sid)
        state["phase"] = "submitted"
        service.store.update(db, sid, "session", state)
    with pytest.raises(GymError, match="frozen"):
        call("quote_experiment", **request)
    assert len(traces) == 1
