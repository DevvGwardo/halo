import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import palindromeNormalize

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(palindromeNormalize('A man, a plan, a canal: Panama'), True)

    def test_case_1(self):
        self.assertEqual(palindromeNormalize("No 'x' in Nixon"), True)

    def test_case_2(self):
        self.assertEqual(palindromeNormalize('Was it a car or a cat I saw?'), True)



if __name__ == "__main__":
    unittest.main()
