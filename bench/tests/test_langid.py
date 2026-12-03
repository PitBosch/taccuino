import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langid import is_italian  # noqa: E402


class TestLangId(unittest.TestCase):
    def test_italian(self):
        self.assertTrue(is_italian("allora domani facciamo il punto sul progetto con il cliente e poi vediamo"))
        self.assertTrue(is_italian("sì, il deploy della pipeline è andato, però la build non è verde"))

    def test_short_never_flagged(self):
        self.assertTrue(is_italian("okay thanks"))

    def test_other_languages(self):
        self.assertFalse(is_italian("so tomorrow we will review the project with the client and then we see"))
        self.assertFalse(is_italian("entonces mañana revisamos el proyecto con el cliente y luego vemos"))
        self.assertFalse(is_italian("alors demain nous verrons le projet avec le client et puis nous verrons"))


if __name__ == "__main__":
    unittest.main()
