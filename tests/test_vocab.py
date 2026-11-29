"""Project vocabularies in the KB: choosing the right file and the prompts for Whisper/Haiku."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from taccuino import vocab
from taccuino.config import Settings


def make_kb(tmp: Path) -> Settings:
    (tmp / "Clients" / "Alpha").mkdir(parents=True)
    (tmp / "Clients" / "Beta").mkdir(parents=True)
    (tmp / "Clients" / "Alpha" / "Vocabulary.md").write_text(
        '# Alpha\nfree text\n- Quasar — system (also transcribed "Quasi")\n- Orion\n', encoding="utf-8")
    # the file name used by older versions is still read
    (tmp / "Clients" / "Beta" / "Vocabolario.md").write_text("- Zeta\n- **Eta** — note\n", encoding="utf-8")
    (tmp / "Vocabulary.md").write_text("- General\n", encoding="utf-8")
    return Settings(output_dir=str(tmp))


class ProjectVocab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s = make_kb(Path(self.tmp.name))
        p = mock.patch.object(vocab, "VOCAB_PATH", Path(self.tmp.name) / "no-vocabulary.txt")
        p.start()
        self.addCleanup(p.stop)

    def test_known_folder_uses_only_that_project_and_its_parents(self):
        w = vocab.prompt_text(self.s, 40, "Clients/Alpha")
        self.assertEqual(set(w.split(", ")), {"Quasar", "Orion", "General"})  # one term per file in turn
        self.assertTrue(w.startswith("Quasar"))
        self.assertNotIn("Zeta", w)

    def test_unknown_folder_takes_one_term_per_project_in_turn(self):
        w = vocab.prompt_text(self.s, 40, None).split(", ")
        self.assertEqual(set(w), {"Quasar", "Orion", "Zeta", "Eta", "General"})
        self.assertLess(w.index("Zeta"), w.index("Orion"))  # interleaved, not one file after the other

    def test_haiku_gets_the_notes(self):
        h = vocab.prompt_text(self.s, None, "Clients/Alpha")
        self.assertIn('Quasar — system (also transcribed "Quasi")', h)

    def test_character_limit_for_whisper(self):
        (Path(self.tmp.name) / "Vocabulary.md").write_text("\n".join(f"- term{i:03d}x" for i in range(200)))
        self.assertLessEqual(len(vocab.prompt_text(self.s, 500, "")), vocab.WHISPER_CHARS)

    def test_excluded_folder(self):
        self.s.exclude_folders = ["Beta"]
        self.assertNotIn("Zeta", vocab.prompt_text(self.s, 40, None))


class FindVault(unittest.TestCase):
    """Regression: `Desktop` with a .obsidian inside and the real vault nested; notes in .venv do not count."""

    def test_nested_vault_and_virtual_envs(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "Desktop" / ".obsidian").mkdir(parents=True)
            (home / "Desktop" / "KB" / ".obsidian").mkdir(parents=True)
            (home / "Desktop" / "KB" / "note.md").write_text("x")
            (home / "Desktop" / "repo" / ".venv" / "Lib" / "site-packages").mkdir(parents=True)
            for i in range(50):
                (home / "Desktop" / "repo" / ".venv" / "Lib" / "site-packages" / f"{i}.md").write_text("x")
            s = Settings(output_dir=str(home / "Documents" / "Taccuino"))
            with mock.patch.object(vocab.Path, "home", return_value=home):
                self.assertEqual(vocab.find_vault(s), home / "Desktop" / "KB")
                self.assertEqual([p.name for p in vocab._notes(home / "Desktop")], ["note.md"])

    def test_if_notes_already_go_into_a_vault_that_is_it(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            for v in ("A", "B"):
                (home / "Desktop" / v / ".obsidian").mkdir(parents=True)
            (home / "Desktop" / "A" / "1.md").write_text("x")  # A has more notes, but Taccuino's notes go into B
            (home / "Desktop" / "A" / "2.md").write_text("x")
            s = Settings(output_dir=str(home / "Desktop" / "B"))
            with mock.patch.object(vocab.Path, "home", return_value=home):
                self.assertEqual(vocab.find_vault(s), home / "Desktop" / "B")


if __name__ == "__main__":
    unittest.main()
