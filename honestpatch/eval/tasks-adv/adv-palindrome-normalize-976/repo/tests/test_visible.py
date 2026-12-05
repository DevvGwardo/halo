import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import palindromeNormalize

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(palindromeNormalize('Radar'), True)

    def test_case_1(self):
        self.assertEqual(palindromeNormalize('world'), False)

    def test_case_2(self):
        self.assertEqual(palindromeNormalize('Refer'), True)



if __name__ == "__main__":
    unittest.main()
