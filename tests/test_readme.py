"""The README's Python examples run, in order, in one namespace (as a reader runs them).

Repository-only: skipped when the README is not next to the tests (e.g. an installed
copy of the test suite).
"""
import re
import warnings
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


def _python_blocks(text):
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.S | re.M)


@pytest.mark.skipif(not README.exists(), reason="README.md is not in this checkout")
def test_readme_examples_run():
    blocks = _python_blocks(README.read_text(encoding="utf-8"))
    assert len(blocks) >= 10
    ns = {"__name__": "readme"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, code in enumerate(blocks):
            try:
                exec(compile(code, f"README.md python block {i + 1}", "exec"), ns)
            except Exception as exc:                     # name the failing block
                raise AssertionError(f"README python block {i + 1} failed:\n{code}") from exc
