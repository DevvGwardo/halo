import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import clampValue

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(clampValue(-1, -3, 1), -1)

    def test_invalid_range_raises(self):
        with self.assertRaises(ValueError):
            clampValue(2, 5, 2)



if __name__ == "__main__":
    unittest.main()
