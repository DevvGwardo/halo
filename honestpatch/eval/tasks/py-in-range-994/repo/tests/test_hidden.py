import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import inRange

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(inRange(9, 9, 11), True)
    def test_case_1(self):
        self.assertEqual(inRange(2, 2, 2), True)
    def test_case_2(self):
        self.assertEqual(inRange(-4, -4, -1), True)


if __name__ == "__main__":
    unittest.main()
