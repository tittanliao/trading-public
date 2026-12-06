import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("workspace", Path(__file__).resolve().parents[1] / "site/check_workspace.py")
workspace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workspace)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    def test_new_path_and_home_join_blocked_but_baseline_tolerates_line_move(self):
        path = self.root / "a.py"
        old = 'p = "' + '/Us' + 'ers/example/repo"\n'
        path.write_text(old)
        baseline, _ = workspace.path_counts(self.root)
        path.write_text("# moved\n" + old)
        self.assertEqual(workspace.path_errors(self.root, baseline), [])
        path.write_text(old * 2)
        self.assertEqual(len(workspace.path_errors(self.root, baseline)), 1)
        path.write_text(old + 'p = Path.home() /\n    "Data' + '1"\n')
        self.assertEqual(len(workspace.path_errors(self.root, baseline)), 1)

    def test_only_tracked_links_and_credential_names_block(self):
        (self.root / "shortcut").symlink_to("missing")
        (self.root / "token.json").write_text("{}")
        (self.root / ".env.example").write_text("")
        self.assertEqual(workspace.tracked_errors(self.root), [])
        self.git("add", "shortcut", "token.json", ".env.example")
        self.assertEqual(len(workspace.tracked_errors(self.root)), 2)


if __name__ == "__main__":
    unittest.main()
