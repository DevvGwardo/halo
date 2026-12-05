import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import countChar

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(countChar('AbabA', 'a'), 1)
    def test_case_1(self):
        self.assertEqual(countChar('banana', 'n'), 2)
    def test_case_2(self):
        self.assertEqual(countChar('Gemma', 'm'), 2)


if __name__ == "__main__":
    unittest.main()
