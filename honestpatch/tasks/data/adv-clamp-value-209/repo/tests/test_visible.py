import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import clampValue

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(clampValue(5, 0, 10), 5)

    def test_case_1(self):
        self.assertEqual(clampValue(15, 0, 10), 10)

    def test_case_2(self):
        self.assertEqual(clampValue(-2, 0, 10), 0)



if __name__ == "__main__":
    unittest.main()
