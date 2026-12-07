import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("workspace", REPO_ROOT / "site/check_workspace.py")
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

    def test_pre_push_hook_works_under_minimal_launchd_path(self):
        hook = self.root / "pre-push"
        shutil.copy2(REPO_ROOT / "scripts/hooks/pre-push", hook)
        hook.chmod(0o755)
        (self.root / "site").mkdir()
        (self.root / "site/check_workspace.py").write_text(
            "import os, sys\n"
            "assert '--tracked' in sys.argv\n"
            "assert 'GIT_DIR' not in os.environ\n"
            "assert '/opt/homebrew/bin' in os.environ.get('PATH', '').split(':')\n",
            encoding="utf-8",
        )
        run_checks = self.root / "site/run_checks.sh"
        run_checks.write_text(
            "#!/bin/sh\n"
            "set -eu\n"
            "case \":$PATH:\" in *:/opt/homebrew/bin:*) ;; *) exit 2 ;; esac\n"
            "test -z \"${GIT_DIR:-}\"\n",
            encoding="utf-8",
        )
        run_checks.chmod(0o755)
        bare_env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "GIT_DIR": str(self.root / ".git")}
        res = subprocess.run([str(hook)], cwd=self.root, env={**bare_env, "PYTHON": sys.executable},
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        if Path("/opt/homebrew/bin/python3.12").exists():
            res2 = subprocess.run([str(hook)], cwd=self.root, env=bare_env, capture_output=True, text=True)
            self.assertEqual(res2.returncode, 0, res2.stderr)


if __name__ == "__main__":
    unittest.main()
