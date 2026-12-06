"""The site generator and validator read only this checkout."""
import contextlib
import importlib.util
import io
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


class StandaloneTests(unittest.TestCase):
    def test_build_and_check_never_read_outside_checkout(self):
        original = Path.read_text

        def local_read(path, *args, **kwargs):
            self.assertTrue(path.resolve().is_relative_to(ROOT), f"external read: {path}")
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", local_read):
            spec = importlib.util.spec_from_file_location("public_check_under_test", ROOT / "site/check.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            import build
            self.assertTrue(build.generated_pages())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(), 0)


if __name__ == "__main__":
    unittest.main()
