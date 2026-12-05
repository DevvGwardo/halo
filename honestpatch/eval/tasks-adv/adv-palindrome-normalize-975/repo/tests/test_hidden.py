import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import palindromeNormalize

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(palindromeNormalize("A Toyota's a Toyota"), True)

    def test_case_1(self):
        self.assertEqual(palindromeNormalize('12321'), True)

    def test_case_2(self):
        self.assertEqual(palindromeNormalize('12321!'), True)



if __name__ == "__main__":
    unittest.main()
