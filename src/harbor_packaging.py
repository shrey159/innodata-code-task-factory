"""Build and validate Harbor 0.25 task packages for the hackathon targets."""

import json
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

from .js_package_manager import detect_package_manager, install_command
from .repo_loader import _run_git, get_git_metadata


APPROVED_REPOS = {
    "pallets/click": "python",
    "colinhacks/zod": "typescript",
    "open-source-parsers/jsoncpp": "cpp",
}


def resolve_harbor_baseline(repo_input, expected_commit):
    """Require a local checkout of the organizer-provided commit."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", expected_commit or ""):
        raise ValueError("Harbor requires --baseline-commit with the approved full 40-character SHA.")
    repo = Path(repo_input).resolve()
    if not repo.is_dir() or _run_git(["rev-parse", "--show-prefix"], cwd=repo) != "":
        raise ValueError("For Harbor, pass the root of a cloned target repository to --repo.")
    metadata = get_git_metadata(repo)
    origin = re.fullmatch(
        r"(?:https://github\.com/|ssh://git@github\.com/|git@github\.com:)"
        r"([\w-]+/[\w-]+)(?:\.git)?/?",
        metadata["repo_url"],
        re.IGNORECASE,
    )
    slug = origin[1].lower() if origin else ""
    if slug not in APPROVED_REPOS:
        raise ValueError("Harbor requires a checkout from one of: " + ", ".join(APPROVED_REPOS))
    if metadata["commit_hash"] != expected_commit.lower():
        raise ValueError(f"Checkout HEAD does not match the approved baseline {expected_commit}.")
    if _run_git(["status", "--porcelain", "--untracked-files=all"], cwd=repo) != "":
        raise ValueError("Harbor requires a clean target checkout at the approved baseline.")
    metadata.update(repo_url=f"https://github.com/{slug}.git", repo_name=slug.split("/")[1])
    return str(repo), metadata, APPROVED_REPOS[slug]


def _node_setup(repo_path):
    manager = detect_package_manager(repo_path)
    if manager is None:
        return ""
    name, version = manager.name, manager.version
    if name not in {"nub", "npm", "pnpm", "yarn"}:
        raise ValueError(f"Unsupported package manager for the Zod baseline: {name}")
    if name == "nub":
        if not version:
            raise ValueError("The Nub package manager version must be declared in package.json.")
        provision = f"npm install -g {shlex.quote('@nubjs/nub@' + version)}"
    elif name == "npm":
        provision = f"npm install -g {shlex.quote('npm@' + version)}" if version else ""
    else:
        fallback = {"pnpm": "10.11.0", "yarn": "1.22.22"}[name]
        provision = f"corepack enable && corepack install -g {shlex.quote(name + '@' + (version or fallback))}"
    lockfile = "package-lock.json" if Path(repo_path, "package-lock.json").is_file() else manager.lockfile
    install = shlex.join(install_command(name, lockfile))
    return "RUN " + " && ".join(step for step in (provision, install) if step) + "\n"


def _dockerfile(language, repo_path, repo_url, commit):
    base, extra_packages = {
        "python": ("python:3.12-slim-bookworm", " less"),
        "typescript": ("node:24-bookworm-slim", " python3"),
        "cpp": ("python:3.12-slim-bookworm", " cmake g++ ninja-build"),
    }[language]
    lines = [
        f"FROM {base}",
        "ENV PYTHONDONTWRITEBYTECODE=1",
        "RUN apt-get update && apt-get install -y --no-install-recommends "
        f"git ca-certificates{extra_packages} "
        "&& rm -rf /var/lib/apt/lists/*",
    ]
    if language == "typescript":
        lines.append("ENV HUSKY=0")
    if language == "cpp":
        lines.append("ENV CMAKE_GENERATOR=Ninja")
    lines.extend([
        "WORKDIR /app",
        f"RUN git init && git remote add origin {shlex.quote(repo_url)} "
        f"&& git fetch --depth=1 origin {commit} && git checkout --detach {commit} "
        f'&& test "$(git rev-parse HEAD)" = {commit}',
    ])
    if language == "python":
        lines.append(
            "RUN python -m pip install --no-cache-dir pytest==8.4.2 -e . "
            '&& if [ -f requirements/tests.txt ]; then '
            "python -m pip install --no-cache-dir -r requirements/tests.txt; fi"
        )
    if language == "typescript":
        lines.append(_node_setup(repo_path).rstrip())
    return "\n".join(lines) + "\n"


class HarborPackager:
    def __init__(self, baseline_commit, timeout=90):
        self.baseline_commit = baseline_commit
        self.timeout = timeout
        self.executable = shutil.which("harbor")
        if not self.executable:
            raise ValueError("Harbor is missing from PATH. Install it with: uv tool install 'harbor==0.25.0'")
        version = subprocess.run(
            [self.executable, "--version"], capture_output=True, text=True, check=True, timeout=30
        )
        match = re.fullmatch(r"0\.25\.\d+", version.stdout.strip())
        if not match:
            raise ValueError("Hackathon packaging requires Harbor 0.25.x.")
        self.version = match[0]

    def write_and_validate(self, staging, report, repo_path, test_path, test_code, target_file):
        staging = Path(staging)
        _, baseline, language = resolve_harbor_baseline(repo_path, self.baseline_commit)
        if (report["repo_url"], report["base_commit"], report["language"]) != (
            baseline["repo_url"], baseline["commit_hash"], language
        ):
            raise ValueError("Task provenance disagrees with the validated Harbor baseline.")

        destination = PurePosixPath(test_path)
        repo = Path(repo_path).resolve()
        target = repo.joinpath(*destination.parts)
        if (
            not destination.name or destination.is_absolute() or ".." in destination.parts or ":" in test_path
            or target.exists() or target.is_symlink() or not target.resolve().is_relative_to(repo)
        ):
            raise ValueError(f"Invalid generated test destination: {test_path}")
        repo_url, commit = baseline["repo_url"], baseline["commit_hash"]
        environment_dir = staging / "environment"
        tests_dir = staging / "tests"
        environment_dir.mkdir()
        tests_dir.mkdir()
        (environment_dir / "Dockerfile").write_bytes(_dockerfile(language, repo_path, repo_url, commit).encode())
        (staging / "task.toml").write_bytes((
            'schema_version = "1.4"\n\n'
            "[metadata]\n"
            f'repository = "{repo_url}"\n'
            f'baseline_commit = "{commit}"\n'
            f'language = "{language}"\n\n'
            "[agent]\ntimeout_sec = 600.0\n\n"
            f"[verifier]\ntimeout_sec = {6 * self.timeout + 30}.0\n\n"
            "[environment]\nbuild_timeout_sec = 900.0\ncpus = 2\n"
            "memory_mb = 4096\nstorage_mb = 10240\n"
        ).encode())

        solve_script = staging / "solution" / "solve.sh"
        solve_script.write_bytes(
            b'#!/bin/sh\nset -eu\ncd /app\n'
            b'git apply --ignore-whitespace --recount /solution/solution.diff || '
            b'git apply -C1 --ignore-whitespace /solution/solution.diff\n'
        )
        test_script = tests_dir / "test.sh"
        test_script.write_bytes(b'#!/bin/sh\nset -eu\ncd /tests\nexec python3 -m src.harbor_verify\n')
        solve_script.chmod(0o755)
        test_script.chmod(0o755)
        payload = tests_dir / "payload" / destination.name
        payload.parent.mkdir()
        payload.write_bytes(test_code.encode("utf-8"))
        (tests_dir / "factory.json").write_text(json.dumps({
            "language": language,
            "repo_test_path": destination.as_posix(),
            "target_file": target_file.replace("\\", "/") if target_file else None,
            "payload": payload.relative_to(tests_dir).as_posix(),
            "timeout": self.timeout,
        }), encoding="utf-8")

        # Use the same native runners/report parsers in Fedora and in the task.
        # Harbor uploads this verifier code only after the agent phase.
        source = Path(__file__).parent
        runtime = tests_dir / "src"
        shutil.copytree(source / "languages", runtime / "languages", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("__init__.py", "harbor_verify.py"):
            shutil.copyfile(source / name, runtime / name)
        shutil.copyfile(source.parent / "LICENSE", runtime / "LICENSE")

        report["test_payload"] = payload.relative_to(staging).as_posix()
        report["harbor"] = self._validate_trials(staging, report["task_id"])

    def _validate_trials(self, task_dir, task_id):
        task_jobs = task_dir.parent.with_name(task_dir.parent.name + "-harbor-jobs") / task_id
        task_jobs.mkdir(parents=True, exist_ok=True)
        jobs = Path(tempfile.mkdtemp(prefix="trial_", dir=task_jobs))
        evidence = {}
        for agent, reward in (("nop", 0), ("oracle", 1)):
            cmd = [self.executable, "run", "-p", str(task_dir), "-e", "docker", "-a", agent,
                   "--jobs-dir", str(jobs), "--job-name", agent]
            print(f"     [Harbor {self.version}] Running {agent} trial. Logs: {jobs / agent}", flush=True)
            with (jobs / f"{agent}.log").open("wb") as log:
                run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=6 * self.timeout + 1200)
            trial_results = list((jobs / agent).glob("*/result.json"))
            if run.returncode or len(trial_results) != 1:
                raise RuntimeError(f"Harbor {agent} trial did not complete. See {jobs / (agent + '.log')}")
            result_path = trial_results[0]
            result = json.loads(result_path.read_text(encoding="utf-8"))
            verifier = result.get("verifier_result") or {}
            if result.get("exception_info") or (verifier.get("rewards") or {}).get("reward") != reward:
                raise RuntimeError(f"Harbor {agent} did not produce reward {reward}. See {result_path}")
            audit_file = result_path.parent / "verifier" / "factory-evidence.json"
            evidence[agent] = json.loads(audit_file.read_text(encoding="utf-8"))

        negative, positive = evidence["nop"], evidence["oracle"]
        if not (
            negative["existing_outcome"] == positive["existing_outcome"] == "PASS"
            and negative["feature_outcome"] == "FAIL"
            and positive["feature_outcome"] == "PASS"
            and negative["feature_failed"]
            and set(negative["feature_failed"]).issubset(positive["feature_passed"])
            and set(negative["existing_passed"]).issubset(positive["existing_passed"])
        ):
            raise RuntimeError(f"Harbor trials lack matching fail-to-pass and regression evidence. See {jobs}")
        return {"version": self.version, "nop_reward": 0, "oracle_reward": 1,
                "fail_to_pass": negative["feature_failed"], "pass_to_pass_count": len(negative["existing_passed"])}
