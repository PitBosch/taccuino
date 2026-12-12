"""The harness abstraction: fake harness executables (small Python scripts), no real LLM is ever called."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from taccuino import jira, llm, platforms
from taccuino.config import Settings
from taccuino.summarize import choose_folder

FAKE = f"""#!{sys.executable}
import json, os, sys
rec = {{"argv": sys.argv[1:], "stdin": sys.stdin.read(), "cwd": os.getcwd(),
        "perm": os.environ.get("OPENCODE_PERMISSION")}}
with open(os.environ["FAKE_OUT"], "w") as f:
    json.dump(rec, f)
if os.environ.get("FAKE_FAIL"):
    sys.stderr.write("boom: not logged in")
    sys.exit(3)
print(os.environ.get("FAKE_REPLY", "FOLDER: Work/Alpha\\nREASON: ok"))
"""


@unittest.skipIf(platforms.IS_WIN, "fake harnesses are POSIX scripts")
class Harnesses(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.exe = self.dir / "fake-harness"
        self.exe.write_text(FAKE)
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR)
        self.out = self.dir / "rec.json"
        env = mock.patch.dict(os.environ, {"FAKE_OUT": str(self.out)})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)

    def settings(self, **kw) -> Settings:
        return Settings(output_dir=str(self.dir / "notes"), **kw)

    def rec(self) -> dict:
        return json.loads(self.out.read_text())

    def test_claude_argv_unchanged(self):
        s = self.settings(claude_bin=str(self.exe))
        self.assertEqual(llm.run_llm(s, "hello"), "FOLDER: Work/Alpha\nREASON: ok")
        r = self.rec()
        self.assertEqual(r["stdin"], "hello")
        self.assertEqual(r["argv"], ["-p", "--output-format", "text", "--no-session-persistence", "--disallowedTools",
                                     "Bash", "Edit", "Write", "WebFetch", "WebSearch", "NotebookEdit",
                                     "--model", "haiku"])

    def test_claude_read_dir_and_tools(self):
        s = self.settings(claude_bin=str(self.exe))
        llm.run_llm(s, "x", read_dir=self.dir)
        r = self.rec()
        self.assertEqual(r["argv"][11:19], ["--tools", "Read", "Glob", "Grep", "--allowedTools", "Read", "Glob", "Grep"])
        self.assertEqual(Path(r["cwd"]).resolve(), self.dir.resolve())
        llm.run_llm(s, "x", allow_tools=["mcp__x"])
        self.assertEqual(self.rec()["argv"][-4:], ["--allowedTools", "mcp__x", "--model", "haiku"])

    def test_model_override(self):
        llm.run_llm(self.settings(claude_bin=str(self.exe), llm_model="sonnet"), "x")
        self.assertEqual(self.rec()["argv"][-2:], ["--model", "sonnet"])

    def test_codex(self):
        llm.run_llm(self.settings(llm="codex", llm_bin=str(self.exe)), "the prompt")
        r = self.rec()
        self.assertEqual(r["argv"], ["exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
                                     "-c", 'web_search="disabled"', "-"])
        self.assertEqual(r["stdin"], "the prompt")
        llm.run_llm(self.settings(llm="codex", llm_bin=str(self.exe), llm_model="m1"), "x")
        self.assertIn("m1", self.rec()["argv"])

    def test_gemini(self):
        llm.run_llm(self.settings(llm="gemini", llm_bin=str(self.exe)), "the prompt")
        r = self.rec()
        self.assertEqual(r["argv"][:6], ["--approval-mode", "plan", "--output-format", "text", "--model", "flash"])
        self.assertEqual(r["argv"][6], "-p")
        self.assertEqual(r["stdin"], "the prompt")

    def test_opencode(self):
        llm.run_llm(self.settings(llm="opencode", llm_bin=str(self.exe), llm_model="prov/small"), "p")
        r = self.rec()
        self.assertEqual(r["argv"], ["run", "--agent", "plan", "--format", "default", "--model", "prov/small"])
        self.assertEqual(json.loads(r["perm"]), {"edit": "deny", "bash": "deny", "webfetch": "deny"})
        self.assertEqual(r["stdin"], "p")

    def test_custom_command(self):
        s = self.settings(llm="custom", llm_command=[str(self.exe), "--quiet"])
        self.assertEqual(llm.run_llm(s, "q"), "FOLDER: Work/Alpha\nREASON: ok")
        self.assertEqual(self.rec()["argv"], ["--quiet"])
        self.assertEqual(self.rec()["stdin"], "q")
        with self.assertRaises(RuntimeError):
            llm.run_llm(self.settings(llm="custom"), "q")

    def test_errors_surface(self):
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "1"}):
            for kw in ({"claude_bin": str(self.exe)}, {"llm": "codex", "llm_bin": str(self.exe)}):
                with self.assertRaisesRegex(RuntimeError, "not logged in"):
                    llm.run_llm(self.settings(**kw), "x")
        with self.assertRaisesRegex(RuntimeError, "not found"):
            llm.run_llm(self.settings(llm="custom", llm_command=["/nonexistent/harness"]), "x")
        with self.assertRaisesRegex(RuntimeError, "unknown llm"):
            llm.run_llm(self.settings(llm="nope"), "x")

    def test_folder_choice_confined_for_claude(self):
        s = self.settings(claude_bin=str(self.exe))
        (self.dir / "notes" / "Work").mkdir(parents=True)
        self.assertEqual(choose_folder(s, "tr"), ("Work/Alpha", "ok"))
        r = self.rec()
        self.assertIn("--tools", r["argv"])
        self.assertIn("working directory", r["stdin"])

    def test_folder_choice_falls_back_to_the_list(self):
        (self.dir / "notes" / "Work").mkdir(parents=True)
        for kw in ({"llm": "codex", "llm_bin": str(self.exe)},
                   {"llm": "custom", "llm_command": [str(self.exe)]}):
            s = self.settings(**kw)
            self.assertEqual(choose_folder(s, "tr"), ("Work/Alpha", "ok"))
            r = self.rec()
            self.assertIn('"Work"', r["stdin"])
            self.assertNotIn("working directory", r["stdin"])
            self.assertNotEqual(Path(r["cwd"]).resolve(), (self.dir / "notes").resolve())  # no access to the archive
            self.assertNotIn("--tools", r["argv"])

    def test_mcp_tools_are_claude_only(self):
        with self.assertRaisesRegex(RuntimeError, "Claude Code"):
            llm.run_llm(self.settings(llm="codex", llm_bin=str(self.exe)), "x", allow_tools=["mcp__x"])
        with self.assertRaisesRegex(jira.JiraError, "Claude Code"):
            jira.create_issue(self.settings(llm="gemini"), "t")
        self.assertFalse(jira.configured(self.settings(llm="gemini")))

    def test_old_config_keys(self):
        home = self.dir / "home"
        home.mkdir()
        (home / "config.json").write_text(json.dumps({"claude_bin": "/x/claude", "claude_extra_prompt": "Write in English"}))
        with mock.patch("taccuino.config.CONFIG_PATH", home / "config.json"):
            from taccuino.config import load_settings
            s = load_settings()
        self.assertEqual((s.llm, s.claude_bin, llm.executable(s)), ("claude", "/x/claude", "/x/claude"))
        self.assertEqual(llm.extra_prompt(s), "Write in English")
        s.llm_extra_prompt = "New wins"
        self.assertEqual(llm.extra_prompt(s), "New wins")


class Detection(unittest.TestCase):
    def test_pick_prefers_claude_then_first(self):
        self.assertEqual(llm.pick({"gemini": "/g", "claude": "/c"}), "claude")
        self.assertEqual(llm.pick({"opencode": "/o", "gemini": "/g"}), "gemini")
        self.assertEqual(llm.pick({}), "")

    def test_detect_uses_platform_names(self):
        seen = []
        with mock.patch("taccuino.platforms.harness_exe_names", lambda n: [n + ".exe", n + ".cmd"]), \
                mock.patch("shutil.which", lambda e: seen.append(e) or ("/bin/codex.cmd" if e == "codex.cmd" else None)):
            self.assertEqual(llm.detect(), {"codex": "/bin/codex.cmd"})
        self.assertIn("claude.exe", seen)

    def test_platform_names(self):
        from taccuino.platforms import linux, windows
        self.assertEqual(linux.harness_exe_names("codex"), ["codex"])
        self.assertIn("codex.cmd", windows.harness_exe_names("codex"))

    def test_service_path_uses_the_configured_harness(self):
        s = Settings(llm="gemini", llm_bin="/opt/g/bin/gemini")
        self.assertEqual(llm.bin_dirs(s), [str(Path("/opt/g/bin"))])
        self.assertEqual(llm.bin_dirs(Settings(claude_bin="/opt/c/claude")), [str(Path("/opt/c"))])


if __name__ == "__main__":
    unittest.main()
