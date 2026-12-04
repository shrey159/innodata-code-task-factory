"""Harbor verifier entry point. This module runs in the Linux task container."""

import json
from pathlib import Path
import shutil

from .languages import LanguageRegistry, TestRunOutcome


def grade(repo, tests, logs):
    config = json.loads((tests / "factory.json").read_text(encoding="utf-8"))
    adapter = LanguageRegistry.get_adapter(str(repo), language=config["language"])
    adapter._active_target_file = config["target_file"]
    logs.mkdir(parents=True, exist_ok=True)
    reward_path = logs / "reward.txt"
    reward_path.write_text("0\n", encoding="utf-8")
    regression = adapter.run_tests_detailed(str(repo), timeout=config["timeout"])
    print(regression.diagnostics, flush=True)
    audit = {
        "existing_outcome": regression.outcome.value,
        "existing_passed": regression.passed_test_ids,
        "feature_outcome": None,
        "feature_failed": [],
        "feature_passed": [],
    }
    if regression.outcome == TestRunOutcome.PASS:
        target = repo / config["repo_test_path"]
        if target.exists() or target.is_symlink() or not target.resolve().is_relative_to(repo.resolve()):
            print(f"Generated test destination is occupied or invalid: {target}", flush=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tests / config["payload"], target)
            feature = adapter.run_tests_detailed(str(repo), target_test=str(target), timeout=config["timeout"])
            print(feature.diagnostics, flush=True)
            audit.update(
                feature_outcome=feature.outcome.value,
                feature_failed=[name for name in feature.failed_test_ids if adapter.is_new_test(name)],
                feature_passed=[name for name in feature.passed_test_ids if adapter.is_new_test(name)],
            )
            if feature.outcome == TestRunOutcome.PASS and audit["feature_passed"]:
                reward_path.write_text("1\n", encoding="utf-8")
    (logs / "factory-evidence.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    grade(Path("/app"), Path("/tests"), Path("/logs/verifier"))
