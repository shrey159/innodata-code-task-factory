
"""
Feature 6: Standardized Task Packager.

Standardizes tasks into Harbor or SWE-bench task packages:
- task.toml (language-calibrated runtime & test command)
- instruction.md
- solution/solution.diff
- Language-native generated acceptance tests
- validation_report.json

Input: Task artifacts, repo metadata, and verification audit results.
Output: Standardized directory under tasks/<task_id>/.
"""

import json
import os
import shutil
import tempfile
import time
from typing import Dict, Any, Optional

from .languages import BaseLanguageAdapter, PythonAdapter
from .verifier import VerificationResult


class TaskPackager:
    def __init__(self, output_root: str, *, harbor=None):
        self.output_root = os.path.abspath(output_root)
        self.harbor = harbor
        os.makedirs(self.output_root, exist_ok=True)

    def package(
        self,
        task_id: str,
        repo_name: str,
        category: str,
        instruction_md: str,
        solution_diff: str,
        test_code: str,
        verification: VerificationResult,
        overwrite: bool = False,
        language_adapter: Optional[BaseLanguageAdapter] = None,
        manifest: Optional[Dict[str, Any]] = None,
        repo_meta: Optional[Dict[str, str]] = None,
        rigor_check: Optional[Dict[str, Any]] = None,
        repo_path: str = "",
        generated_test_relpath: Optional[str] = None,
        target_file: Optional[str] = None,
    ) -> str:
        """Create a task package and run the configured Harbor gate before publication.

        All artifacts are written to a temporary staging directory first.
        The completed package is moved to its final location only after
        all files have been successfully created.

        Args:
            task_id: Unique task identifier used as directory name.
            repo_name: Name of the target repository.
            category: Task category.
            instruction_md: Feature specification markdown.
            solution_diff: Unified git diff patch.
            test_code: Language-native acceptance test source code.
            verification: VerificationResult from SandboxVerifier.
            overwrite: Whether to replace an existing task directory.
            language_adapter: Language adapter for the target language.
            manifest: Repository manifest metadata.
            repo_meta: Repository metadata (url, commit hash, etc.).
            rigor_check: Optional rigor audit results.
            repo_path: Path to the source repository.
            generated_test_relpath: The generated test relative path, as
                determined during verification. If not provided, falls back
                to the adapter's default computed path.
            target_file: Selected repository source file, used for workspace selection.

        Returns:
            Absolute path to the created task directory.

        Raises:
            ValueError: If required inputs are missing or invalid.
            FileExistsError: If the task directory already exists
                and overwrite is False.
            TypeError: If verification is not a VerificationResult.
        """

        # ---- Input validation ----

        if not task_id or not isinstance(task_id, str):
            raise ValueError("task_id must be a non-empty string.")

        if not repo_name or not isinstance(repo_name, str):
            raise ValueError("repo_name must be a non-empty string.")

        if not category or not isinstance(category, str):
            raise ValueError("category must be a non-empty string.")

        if not instruction_md or not isinstance(instruction_md, str):
            raise ValueError("instruction_md must be a non-empty string.")

        if not solution_diff or not isinstance(solution_diff, str):
            raise ValueError("solution_diff must be a non-empty string.")

        if not test_code or not isinstance(test_code, str):
            raise ValueError("test_code must be a non-empty string.")

        if not isinstance(verification, VerificationResult):
            raise TypeError(
                "verification must be a VerificationResult instance "
                f"from src.verifier, got {type(verification).__name__}."
            )
        verification_valid = verification.is_valid
        if self.harbor and (not verification_valid or not verification.step1_baseline_pass):
            raise ValueError("Harbor tasks require a passing baseline and verified fail-to-pass evidence.")

        # Prevent task_id from escaping the output directory.
        if os.path.basename(task_id) != task_id or task_id in (".", ".."):
            raise ValueError("task_id must be a valid directory name.")

        language_adapter = language_adapter or PythonAdapter()
        manifest = manifest or {}
        repo_meta = repo_meta or {}
        if generated_test_relpath:
            test_file_relpath = generated_test_relpath.replace("\\", "/")
        else:
            test_file_relpath = language_adapter.generated_test_relpath(repo_path).replace("\\", "/")
        environment = language_adapter.get_environment_metadata(repo_path, manifest, test_relpath=test_file_relpath)
        task_dir = os.path.join(self.output_root, task_id)

        # ---- Existing directory handling ----

        if os.path.exists(task_dir) and not overwrite:
            raise FileExistsError(
                f"Task directory already exists: {task_dir}. "
                f"Use overwrite=True to replace it."
            )

        # ---- Stage package in temporary directory ----

        staging_dir = tempfile.mkdtemp(
            prefix=f".{task_id}_stage_" if self.harbor else f"{task_id}_stage_",
            dir=self.output_root,
        )

        try:
            solution_dir = os.path.join(staging_dir, "solution")
            test_path = os.path.join(staging_dir, *test_file_relpath.split("/"))

            os.makedirs(solution_dir, exist_ok=True)

            # 1. Write instruction.md
            with open(
                os.path.join(staging_dir, "instruction.md"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(instruction_md)

            # 2. Write solution/solution.diff
            with open(
                os.path.join(solution_dir, "solution.diff"),
                "w",
                encoding="utf-8",
                newline="\n",
            ) as f:
                f.write(solution_diff)

            created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ")
            if not self.harbor:
                os.makedirs(os.path.dirname(test_path), exist_ok=True)
                with open(test_path, "w", encoding="utf-8") as f:
                    f.write(test_code)
                toml_content = language_adapter.format_task_toml(
                    task_id=task_id,
                    repo_name=repo_name,
                    category=category,
                    created_at=created_at,
                    env_meta=environment,
                    repo_meta=repo_meta,
                )
                with open(os.path.join(staging_dir, "task.toml"), "w", encoding="utf-8") as f:
                    f.write(toml_content)

            # 5. Write validation_report.json
            report = {
                "task_id": task_id,
                "repo_name": repo_name,
                "category": category,
                "repo_url": repo_meta.get("repo_url", ""),
                "base_commit": repo_meta.get("commit_hash", ""),
                "language": language_adapter.language_id,
                "created_at": created_at,
                "status": (
                    "VERIFIED"
                    if verification_valid
                    else "FAILED_VERIFICATION"
                ),
                "checks": {
                    "step1_baseline_pass": verification.step1_baseline_pass,
                    "step2_negative_fail": verification.step2_negative_fail,
                    "step3_positive_pass": verification.step3_positive_pass,
                    "patch_applied_cleanly": verification.patch_applied_cleanly,
                },
                "environment": environment,
                "evaluation": {
                    "fail_to_pass": list(verification.fail_to_pass),
                    "pass_to_pass": list(verification.pass_to_pass),
                },
                "logs": verification.logs,
            }
            if rigor_check is not None:
                report["rigor_check"] = rigor_check
            if self.harbor:
                self.harbor.write_and_validate(
                    staging_dir, report, repo_path, test_file_relpath, test_code, target_file
                )

            with open(
                os.path.join(staging_dir, "validation_report.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(report, f, indent=2)

            # ---- Replace existing package if overwrite is enabled ----

            if overwrite and os.path.exists(task_dir):
                shutil.rmtree(task_dir)

            # ---- Move completed package to final destination ----

            shutil.move(staging_dir, task_dir)

        except Exception:
            # Clean up staging directory if packaging fails.
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        return task_dir
