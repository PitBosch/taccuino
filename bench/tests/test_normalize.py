import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from normalize import normalize  # noqa: E402


class TestNormalize(unittest.TestCase):
    def test_case_and_punctuation(self):
        self.assertEqual(normalize("Allora, Va Bene! Sì? Certo..."), "allora va bene sì certo")

    def test_apostrophes_unified_and_split(self):
        for s in ("l'azienda", "l’azienda", "l‘azienda", "l`azienda", "l´azienda"):
            self.assertEqual(normalize(s), "l azienda")
        self.assertEqual(normalize("un po'"), "un po")
        self.assertEqual(normalize("dell'altro"), normalize("dell' altro"))

    def test_e_apostrophe_is_e_grave(self):
        self.assertEqual(normalize("E' così"), "è così")
        self.assertEqual(normalize("e' vero"), normalize("è vero"))

    def test_accents(self):
        self.assertEqual(normalize("perché"), normalize("perchè"))
        self.assertNotEqual(normalize("e"), normalize("è"))
        self.assertNotEqual(normalize("si"), normalize("sì"))

    def test_numbers_to_words(self):
        self.assertEqual(normalize("3"), "tre")
        self.assertEqual(normalize("ne ho 21"), "ne ho ventuno")
        self.assertEqual(normalize("nel 2026"), "nel duemilaventisei")
        self.assertEqual(normalize("1.000 euro"), "mille euro")
        self.assertEqual(normalize("3,5"), "tre virgola cinque")
        self.assertEqual(normalize("10%"), "dieci per cento")
        self.assertEqual(normalize("alle 10:30"), "alle dieci trenta")
        self.assertEqual(normalize("il 1° punto"), "il primo punto")
        self.assertEqual(normalize("v2"), "v due")

    def test_digits_and_words_agree(self):
        self.assertEqual(normalize("ci sono 3 persone"), normalize("ci sono tre persone"))
        self.assertEqual(normalize("12 mesi"), normalize("dodici mesi"))

    def test_fillers_and_spaces(self):
        self.assertEqual(normalize("ehm   allora   uhm sì"), "allora sì")
        self.assertEqual(normalize("e-mail"), "e mail")
        self.assertEqual(normalize("  "), "")


if __name__ == "__main__":
    unittest.main()
