"""
Java Language Adapter.
Supports Maven (`pom.xml`) and Gradle (`build.gradle`) parsing, Java class/method scanning,
and JUnit XML test verification.
"""

import glob
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseLanguageAdapter, DEFAULT_IGNORED_DIRS, TestResultMap, parse_junit_xml


_JAVA_IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([^;]+);")
_JAVA_CLASS_RE = re.compile(
    r"^\s*(?:public|protected|private)?\s*(?:abstract|final|static)?\s*(class|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:<[^>]*>)?(?:\s+extends\s+([A-Za-z0-9_.<>]+))?"
)
_JAVA_METHOD_RE = re.compile(
    r"^\s*(?:(public|protected|private)\s+)?(?:static\s+|final\s+|synchronized\s+)*"
    r"([A-Za-z_][A-Za-z0-9_.<>\[\]]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:throws\s+[^{;]+)?\s*(?:\{|;)"
)


class JavaAdapter(BaseLanguageAdapter):
    """Language adapter for Java (Maven / Gradle) repositories."""

    language_id = "java"
    display_name = "Java"
    source_extensions = (".java",)
    test_extensions = ("Test.java", "Tests.java")
    test_framework = "junit"
    test_file_relpath = os.path.join("src", "test", "java", "FeaturePatchTest.java")
    root_test_filename = "FeaturePatchTest.java"

    @classmethod
    def detect_score(cls, repo_path: str) -> int:
        score = 0
        for m in ("pom.xml", "build.gradle", "build.gradle.kts"):
            if os.path.isfile(os.path.join(repo_path, m)):
                score += 45
                break
        java_count, other_count = 0, 0
        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs if d not in DEFAULT_IGNORED_DIRS and d != "target"]
            for f in files:
                low = f.lower()
                if low.endswith(".java"):
                    java_count += 1
                elif low.endswith((".py", ".ts", ".js", ".cpp", ".h", ".go", ".rs")):
                    other_count += 1
            if java_count + other_count >= 120:
                break
        if java_count > 0:
            score += int((java_count / max(1, java_count + other_count)) * 55)
        return min(100, score)

    def inspect_manifest(self, repo_path: str) -> Dict[str, Any]:
        build_tool = "maven" if os.path.isfile(os.path.join(repo_path, "pom.xml")) else "gradle"
        manifests = [m for m in ("pom.xml", "build.gradle", "build.gradle.kts") if os.path.isfile(os.path.join(repo_path, m))]
        return {
            "language": "java",
            "build_tool": build_tool,
            "java_version": ">=17",
            "test_framework": "junit",
            "manifests": manifests,
        }

    def generated_test_relpath(
        self, work_dir: Optional[str] = None, target_file: Optional[str] = None
    ) -> str:
        if not work_dir or not target_file:
            return self.test_file_relpath

        root = os.path.abspath(work_dir)
        target = os.path.abspath(
            target_file if os.path.isabs(target_file) else os.path.join(root, target_file)
        )
        try:
            relative_target = os.path.relpath(target, root)
        except ValueError:
            return self.test_file_relpath
        if relative_target == os.pardir or relative_target.startswith(
            os.pardir + os.sep
        ):
            return self.test_file_relpath

        module_dir = os.path.dirname(target)
        while module_dir != root:
            if any(
                os.path.isfile(os.path.join(module_dir, build_file))
                for build_file in ("pom.xml", "build.gradle", "build.gradle.kts")
            ):
                return os.path.join(
                    os.path.relpath(module_dir, root), self.test_file_relpath
                )
            parent_dir = os.path.dirname(module_dir)
            if parent_dir == module_dir:
                break
            module_dir = parent_dir

        return self.test_file_relpath

    def is_test_file(self, rel_path: str, full_path: str) -> bool:
        norm = rel_path.replace("\\", "/")
        return "/src/test/" in f"/{norm}" or norm.endswith(("Test.java", "Tests.java"))

    def scan_file(self, full_path: str, rel_path: str, summary: Dict[str, Any]) -> None:
        try:
            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except Exception:
            return

        current_cls: Optional[Dict[str, Any]] = None
        for line in lines:
            im = _JAVA_IMPORT_RE.match(line)
            if im:
                summary["imports"].append(im.group(1).strip())
                continue
            cm = _JAVA_CLASS_RE.match(line)
            if cm:
                bases = [cm.group(3).strip()] if cm.group(3) else []
                current_cls = {
                    "file": rel_path,
                    "name": cm.group(2),
                    "kind": cm.group(1),
                    "docstring": "",
                    "bases": bases,
                    "methods": [],
                    "public_methods": [],
                    "private_methods": [],
                    "method_details": [],
                }
                summary["classes"].append(current_cls)
                continue
            mm = _JAVA_METHOD_RE.match(line)
            if mm and current_cls is not None:
                vis = mm.group(1) or "package"
                ret, mname, params_raw = mm.group(2), mm.group(3), mm.group(4)
                if mname in ("if", "for", "while", "switch", "catch"):
                    continue
                params = [p.strip() for p in params_raw.split(",") if p.strip()]
                sig = f"{ret} {mname}({', '.join(params)})"
                current_cls["methods"].append(mname)
                if vis == "private":
                    current_cls["private_methods"].append(sig)
                else:
                    current_cls["public_methods"].append(sig)

    def run_tests(
        self,
        work_dir: str,
        target_test: Optional[str] = None,
        timeout: int = 120,
        **kwargs,
    ) -> Tuple[int, str, Dict[str, str]]:
        if os.path.isfile(os.path.join(work_dir, "pom.xml")):
            mvn = shutil.which("mvn")
            if not mvn:
                return -1, "mvn is not installed in PATH.", {}
            cmd = [mvn, "-B", "test"]
            if target_test:
                cmd.append("-Dtest=FeaturePatchTest")
        else:
            wrapper_name = "gradlew.bat" if os.name == "nt" else "gradlew"
            gradlew = os.path.join(work_dir, wrapper_name)
            gradle = gradlew if os.path.isfile(gradlew) else shutil.which("gradle")
            if not gradle:
                return -1, "gradle is not installed in PATH.", {}
            cmd = [gradle, "test"]
            if target_test:
                cmd.extend(["--tests", "FeaturePatchTest"])

        clear_error = self.clear_stale_test_reports(work_dir)
        if clear_error:
            return -1, clear_error, {}

        try:
            res = subprocess.run(
                cmd, cwd=work_dir, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
            )
            diagnostics = res.stdout + "\n" + res.stderr
            return (
                res.returncode,
                diagnostics,
                self.collect_test_results(work_dir, res.returncode, diagnostics),
            )
        except subprocess.TimeoutExpired:
            return -1, f"Java test execution timed out after {timeout} seconds.", {}
        except Exception as e:
            return -1, f"Java test execution failed: {e}", {}

    @staticmethod
    def test_report_globs(work_dir: str) -> List[str]:
        if os.path.isfile(os.path.join(work_dir, "pom.xml")):
            return [
                os.path.join(
                    work_dir, "**", "target", "surefire-reports", "TEST-*.xml"
                )
            ]
        return [
            os.path.join(
                work_dir, "**", "build", "test-results", "**", "TEST-*.xml"
            )
        ]

    def clear_stale_test_reports(self, work_dir: str) -> Optional[str]:
        try:
            for report_glob in self.test_report_globs(work_dir):
                for stale_report in glob.glob(report_glob, recursive=True):
                    os.remove(stale_report)
        except OSError as exc:
            return f"Could not clear stale Java test report: {exc}"
        return None

    def collect_test_results(
        self,
        work_dir: str,
        exit_code: int,
        diagnostics: str = "",
    ) -> TestResultMap:
        results = TestResultMap()
        discovered_count = 0
        found_report = False
        report_errors = []
        for report_glob in self.test_report_globs(work_dir):
            for xml_file in glob.glob(report_glob, recursive=True):
                found_report = True
                parsed = parse_junit_xml(xml_file)
                for test_id, status in parsed.items():
                    results[test_id] = status
                    detail = parsed.failure_details.get(test_id)
                    if detail:
                        results.failure_details[test_id] = detail
                    else:
                        results.failure_details.pop(test_id, None)
                discovered_count += parsed.discovered_count or 0
                if parsed.report_error:
                    report_errors.append(parsed.report_error)
        if found_report:
            results.discovered_count = discovered_count
            results.report_present = True
        if report_errors:
            results.report_error = "; ".join(report_errors)
        elif exit_code == 0 and not found_report:
            results.report_error = "Java JUnit report is missing."
        if re.search(
            r"\bcompilation error\b|failed to execute goal [^\r\n]*maven-compiler-plugin|"
            r"execution failed for task ['\"]:[^'\"]*compile(?:Java|TestJava)['\"]",
            diagnostics,
            re.IGNORECASE | re.DOTALL,
        ):
            results.report_error = (
                (results.report_error + " " if results.report_error else "")
                + "Java build reported a compilation failure."
            )
        return results

    def is_real_failure(self, code: int, out: str) -> bool:
        return code > 0 and "is not installed in PATH" not in out

    def has_no_tests_evidence(self, exit_code: int, diagnostics: str, results: Dict[str, str]) -> bool:
        lower = diagnostics.lower()
        return (
            exit_code == 0
            and not results
            and (
                any(message in lower for message in (
                    "no tests to run",
                    "no tests found for given includes",
                    "no tests found",
                ))
                or bool(re.search(r"\btask\s+:\S*test\s+no-source\b", lower))
            )
        )

    def is_new_test(self, test_id: str) -> bool:
        return "FeaturePatchTest" in test_id

    def get_leakage_regexes(self) -> List[re.Pattern]:
        return [re.compile(r"\b[a-zA-Z0-9_\-./]+\.java:\d+(?::\d+)?\b", re.IGNORECASE)]

    def get_environment_metadata(self, repo_path: str, manifest: Dict[str, Any], test_relpath: Optional[str] = None) -> Dict[str, Any]:
        cmd = "mvn test -Dtest=FeaturePatchTest" if manifest.get("build_tool") == "maven" else "./gradlew test --tests FeaturePatchTest"
        return {
            "java_version": manifest.get("java_version", ">=17"),
            "build_tool": manifest.get("build_tool", "maven"),
            "test_command": cmd,
        }
