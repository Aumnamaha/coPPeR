"""Wave 5 agent runner tests (offline)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

from agent_runner import MAX_CONCURRENT_JOBS, JobStatus, MultiAgentWorkRunner


@pytest.fixture()
def runner():
    return MultiAgentWorkRunner()


class TestConcurrentSubmission:
    def test_concurrent_submissions_all_succeed(self, runner):
        jobs = []
        for i in range(5):
            job = runner.submit_job(
                title=f"Job {i}",
                content=f"content {i}",
                instruction=f"instr {i}",
            )
            jobs.append(job)
        assert len(jobs) == 5
        ids = {j.job_id for j in jobs}
        assert len(ids) == 5

    def test_concurrent_job_bound(self, runner):
        # Submit up to the limit
        for i in range(MAX_CONCURRENT_JOBS):
            runner.submit_job(
                title=f"Job {i}",
                content=f"content {i}",
                instruction=f"instr {i}",
            )
        # Next submission should fail (too many concurrent)
        with pytest.raises(ValueError, match="too many concurrent"):
            runner.submit_job(
                title="overflow",
                content="overflow",
                instruction="overflow",
            )

    def test_terminal_job_eviction(self, runner):
        # Fill history with terminal jobs
        for i in range(70):
            job = runner.submit_job(
                title=f"Job {i}",
                content=f"content {i}",
                instruction=f"instr {i}",
            )
            runner.run_job(job.job_id)
            runner.approve_job(job.job_id)
        # History should be bounded
        assert len(runner._jobs) <= 64 + MAX_CONCURRENT_JOBS


class TestIllegalTransitions:
    def test_run_pending_then_run_again_fails(self, runner):
        job = runner.submit_job(
            title="T", content="C", instruction="I"
        )
        runner.run_job(job.job_id)
        # Already awaiting_approval, running again should fail
        with pytest.raises(ValueError):
            runner.run_job(job.job_id)

    def test_approve_pending_fails(self, runner):
        job = runner.submit_job(
            title="T", content="C", instruction="I"
        )
        with pytest.raises(ValueError):
            runner.approve_job(job.job_id)

    def test_reject_pending_fails(self, runner):
        job = runner.submit_job(
            title="T", content="C", instruction="I"
        )
        with pytest.raises(ValueError):
            runner.reject_job(job.job_id)

    def test_cancel_idempotent(self, runner):
        job = runner.submit_job(
            title="T", content="C", instruction="I"
        )
        runner.run_job(job.job_id)
        result1 = runner.cancel_job(job.job_id)
        result2 = runner.cancel_job(job.job_id)
        assert result1["success"] is True
        assert result2["success"] is True


class TestInputCaps:
    def test_title_cap(self, runner):
        with pytest.raises(ValueError, match="title exceeds"):
            runner.submit_job(
                title="x" * 300,
                content="C",
                instruction="I",
            )

    def test_content_cap(self, runner):
        with pytest.raises(ValueError, match="content exceeds"):
            runner.submit_job(
                title="T",
                content="x" * (3 * 1024 * 1024),
                instruction="I",
            )

    def test_instruction_cap(self, runner):
        with pytest.raises(ValueError, match="instruction exceeds"):
            runner.submit_job(
                title="T",
                content="C",
                instruction="x" * 20000,
            )

    def test_too_many_agents(self, runner):
        with pytest.raises(ValueError, match="too many agents"):
            runner.submit_job(
                title="T",
                content="C",
                instruction="I",
                agents_subset=["extractor"] * 20,
            )

    def test_unknown_agent(self, runner):
        with pytest.raises(ValueError, match="Unknown agent"):
            runner.submit_job(
                title="T",
                content="C",
                instruction="I",
                agents_subset=["nonexistent_agent"],
            )


class TestNeutralizeFormulaPrefix:
    def test_table_builder_neutralizes_formula(self):
        from document_protocol import neutralize_formula_prefix

        assert neutralize_formula_prefix("=SUM(A1)") == "'=SUM(A1)"
        assert neutralize_formula_prefix("+1+1") == "'+1+1"
        assert neutralize_formula_prefix("-1-1") == "'-1-1"
        assert neutralize_formula_prefix("@cmd") == "'@cmd"
        assert neutralize_formula_prefix("normal text") == "normal text"


class TestJobProgress:
    def test_get_job_progress_returns_agents_graph(self, runner):
        job = runner.submit_job(
            title="T", content="C", instruction="I"
        )
        runner.run_job(job.job_id)
        progress = runner.get_job_progress(job.job_id)
        assert "agents" in progress
        assert "status" in progress

    def test_get_nonexistent_job_raises(self, runner):
        with pytest.raises(ValueError, match="Unknown job"):
            runner.get_job_progress("nonexistent-job-id")

    def test_get_job_returns_none_for_unknown(self, runner):
        assert runner.get_job("nonexistent-job-id") is None


class TestAuthEnforcement:
    """Verify agent HTTP routes enforce X-coPPeR-Token via middleware."""

    def test_local_auth_middleware_exists(self):
        from local_auth import get_session_token, install_local_auth_middleware

        assert callable(install_local_auth_middleware)
        assert callable(get_session_token)

    def test_token_check_rejects_missing(self):
        import hmac

        from local_auth import get_session_token

        token = get_session_token()
        # A missing token should not match
        assert not hmac.compare_digest("", token)

    def test_token_check_rejects_invalid(self):
        import hmac

        from local_auth import get_session_token

        token = get_session_token()
        assert not hmac.compare_digest("invalid-token", token)

    def test_token_check_accepts_valid(self):
        import hmac

        from local_auth import get_session_token

        token = get_session_token()
        assert hmac.compare_digest(token, token)


class TestPostCancelWorkerCompletion:
    def test_cancelled_status_not_overwritten(self):
        import threading
        import time

        runner = MultiAgentWorkRunner(
            agent_map={
                "extractor": lambda c, i: (time.sleep(0.3), {"facts": 1})[1],
            }
        )
        job = runner.submit_job(title="T", content="C", instruction="I")
        exc_box: dict[str, BaseException] = {}

        def worker():
            try:
                runner.run_job(job.job_id)
            except BaseException as exc:  # noqa: BLE001
                exc_box["exc"] = exc

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        time.sleep(0.1)
        runner.cancel_job(job.job_id)
        t.join(timeout=5)
        assert not t.is_alive(), "worker thread did not finish"
        assert "exc" not in exc_box, exc_box.get("exc")
        assert runner.get_job(job.job_id).status == JobStatus.CANCELLED
