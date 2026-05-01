"""Sandboxed code execution for the code domain process reward."""

import subprocess
import sys
import tempfile
import os


class CodeSandbox:
    """Executes code + unit tests in isolated subprocesses and returns pass fraction."""

    def run(self, code: str, tests: list[str], timeout: int = 10) -> float:
        """Execute each test against the provided code in a sandboxed subprocess.

        For each test string, combines `code + "\\n" + test` into a temp file and
        runs it with a subprocess. Returns the fraction of tests that pass (exit
        code 0 within the timeout).

        Args:
            code: The solution code to evaluate.
            tests: List of test strings to append to the code and execute.
            timeout: Maximum seconds allowed per test (default 10).

        Returns:
            Fraction of tests that pass (0.0 if no tests provided).
        """
        if not tests:
            return 0.0

        passed = 0

        for test in tests:
            combined = code + "\n" + test
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".py", delete=False
                ) as tmp:
                    tmp.write(combined)
                    tmp_path = tmp.name

                try:
                    result = subprocess.run(
                        [sys.executable, tmp_path],
                        timeout=timeout,
                        capture_output=True,
                    )
                    if result.returncode == 0:
                        passed += 1
                except subprocess.TimeoutExpired:
                    pass  # timeout → test fails
                finally:
                    os.unlink(tmp_path)
            except Exception:
                pass  # any other error → test fails

        return passed / len(tests)
