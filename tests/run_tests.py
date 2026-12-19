"""Plain-assert runner (no pytest needed): python3 tests/run_tests.py"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        assert t is not None and issubclass(t, self.exc), f"expected {self.exc}"
        return True


class _Pytest:
    raises = staticmethod(lambda exc: _Raises(exc))


sys.modules["pytest"] = _Pytest()
import test_weightspace as t  # noqa: E402

failed = 0
for name in sorted(dir(t)):
    if name.startswith("test_"):
        try:
            getattr(t, name)()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
print(f"{'ALL PASS' if not failed else str(failed) + ' FAILED'}")
sys.exit(1 if failed else 0)
