import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import clampValue

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(clampValue(4, 0, 4), 4)

    def test_case_1(self):
        self.assertEqual(clampValue(-9, -9, 0), -9)

    def test_case_2(self):
        self.assertEqual(clampValue(3, 0, 4), 3)



if __name__ == "__main__":
    unittest.main()
