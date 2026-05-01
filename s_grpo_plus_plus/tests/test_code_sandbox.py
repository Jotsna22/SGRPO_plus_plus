"""Tests for CodeSandbox."""

import pytest
from simple_GRPO.s_grpo_plus_plus.code_sandbox import CodeSandbox


@pytest.fixture
def sandbox():
    return CodeSandbox()


def test_all_tests_pass(sandbox):
    code = "def add(a, b): return a + b"
    tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]
    assert sandbox.run(code, tests) == 1.0


def test_all_tests_fail(sandbox):
    code = "def add(a, b): return a - b"  # wrong implementation
    tests = ["assert add(1, 2) == 3", "assert add(2, 3) == 5"]
    assert sandbox.run(code, tests) == 0.0


def test_partial_pass(sandbox):
    code = "def add(a, b): return a + b"
    tests = [
        "assert add(1, 2) == 3",   # passes
        "assert add(1, 2) == 99",  # fails
        "assert add(0, 0) == 0",   # passes
        "assert add(5, 5) == 10",  # passes
    ]
    result = sandbox.run(code, tests)
    assert result == pytest.approx(0.75)


def test_empty_tests_returns_zero(sandbox):
    assert sandbox.run("x = 1", []) == 0.0


def test_exception_in_code_counts_as_fail(sandbox):
    code = "raise ValueError('boom')"
    tests = ["pass"]
    assert sandbox.run(code, tests) == 0.0


def test_syntax_error_counts_as_fail(sandbox):
    code = "def broken(: pass"
    tests = ["pass"]
    assert sandbox.run(code, tests) == 0.0


def test_timeout_counts_as_fail(sandbox):
    code = "import time; time.sleep(60)"
    tests = ["pass"]
    assert sandbox.run(code, tests, timeout=1) == 0.0


def test_default_timeout_is_10_seconds(sandbox):
    import inspect
    sig = inspect.signature(sandbox.run)
    assert sig.parameters["timeout"].default == 10


def test_fraction_calculation(sandbox):
    code = "def f(x): return x * 2"
    # 1 pass out of 3
    tests = [
        "assert f(2) == 4",   # passes
        "assert f(2) == 99",  # fails
        "assert f(2) == 99",  # fails
    ]
    result = sandbox.run(code, tests)
    assert result == pytest.approx(1 / 3)
