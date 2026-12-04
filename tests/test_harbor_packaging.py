import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from src.harbor_packaging import HarborPackager, resolve_harbor_baseline
from src.harbor_verify import grade
from src.packager import TaskPackager
from src.verifier import SandboxVerifier


@pytest.fixture
def click_checkout(tmp_path):
    repo = tmp_path / "click"
    repo.mkdir()
    (repo / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (repo / "service.py").write_text("def ping():\n    return 'pong'\n", encoding="utf-8")
    (repo / "test_existing.py").write_text(
        "from service import ping\ndef test_ping():\n    assert ping() == 'pong'\n", encoding="utf-8"
    )
    for args in (
        ["init", "-q"], ["remote", "add", "origin", "git@github.com:pallets/click.git"],
        ["add", "."],
        ["-c", "user.name=Smoke", "-c", "user.email=smoke@example.org", "commit", "-qm", "baseline"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return repo, commit


def test_baseline_requires_approved_origin_matching_sha_and_clean_checkout(click_checkout):
    repo, commit = click_checkout
    _, meta, language = resolve_harbor_baseline(repo, commit)
    assert meta["repo_url"] == "https://github.com/pallets/click.git"
    assert language == "python"
    with pytest.raises(ValueError, match="does not match"):
        resolve_harbor_baseline(repo, "0" * 40)
    (repo / "service.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clean"):
        resolve_harbor_baseline(repo, commit)
    subprocess.run(["git", "remote", "set-url", "origin", "https://github.com/example/click.git"], cwd=repo, check=True)
    with pytest.raises(ValueError, match="requires a checkout from one of"):
        resolve_harbor_baseline(repo, commit)


def test_package_gate_and_verifier_use_the_same_generated_test(click_checkout, tmp_path):
    repo, commit = click_checkout
    _, meta, _ = resolve_harbor_baseline(repo, commit)
    solution = (
        "--- a/service.py\n+++ b/service.py\n@@ -1,2 +1,5 @@\n def ping():\n     return 'pong'\n"
        "+\n+def hello():\n+    return 'hello'\n"
    )
    test = "import service\ndef test_feature():\n    assert service.hello() == 'hello'\n"
    result = SandboxVerifier(str(repo), strict_patch=True).verify(solution, test, target_file="service.py")
    assert result.is_valid, result.logs
    with (
        patch("src.harbor_packaging.shutil.which", return_value="harbor"),
        patch("src.harbor_packaging.subprocess.run") as run,
    ):
        run.return_value.stdout = "0.25.0"
        run.return_value.stderr = ""
        harbor = HarborPackager(commit)
    packager = TaskPackager(tmp_path / "published", harbor=harbor)

    def exercise_staged_package(staged, task_id):
        assert not (tmp_path / "published" / task_id).exists()
        assert (staged / "solution" / "solve.sh").read_bytes().startswith(b"#!/bin/sh\n")
        assert (staged / "tests" / "test.sh").is_file()
        assert commit in (staged / "environment" / "Dockerfile").read_text(encoding="utf-8")
        for agent, score in (("nop", "0"), ("oracle", "1")):
            checkout = tmp_path / agent
            shutil.copytree(repo, checkout)
            if agent == "oracle":
                subprocess.run(["git", "apply", str(staged / "solution" / "solution.diff")], cwd=checkout, check=True)
            logs = tmp_path / f"{agent}-logs"
            grade(checkout, staged / "tests", logs)
            assert (logs / "reward.txt").read_text(encoding="utf-8").strip() == score
            audit = json.loads((logs / "factory-evidence.json").read_text(encoding="utf-8"))
            assert audit["existing_outcome"] == "PASS"
            assert audit["feature_outcome"] == ("FAIL" if agent == "nop" else "PASS")
        return {"version": "0.25.0", "nop_reward": 0, "oracle_reward": 1}

    with patch.object(harbor, "_validate_trials", side_effect=exercise_staged_package):
        published = Path(packager.package(
            "example", "click", "new_feature", "Implement hello().", solution, test, result,
            repo_meta=meta, repo_path=str(repo), target_file="service.py",
            generated_test_relpath=result.generated_test_relpath,
        ))
    report = json.loads((published / "validation_report.json").read_text(encoding="utf-8"))
    assert (published / report["test_payload"]).read_text(encoding="utf-8") == test
    assert report["harbor"]["oracle_reward"] == 1

    with patch.object(harbor, "_validate_trials", side_effect=RuntimeError("Harbor build failed")):
        with pytest.raises(RuntimeError, match="Harbor build failed"):
            packager.package("rejected", "click", "new_feature", "Implement hello().",
                             solution, test, result, repo_meta=meta, repo_path=str(repo))
    assert sorted(path.name for path in published.parent.iterdir()) == ["example"]
