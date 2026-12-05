import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import repeatStr

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(repeatStr('z', 3), 'zzz')
    def test_case_1(self):
        self.assertEqual(repeatStr('', 5), '')
    def test_case_2(self):
        self.assertEqual(repeatStr('q', 1), 'q')


if __name__ == "__main__":
    unittest.main()
