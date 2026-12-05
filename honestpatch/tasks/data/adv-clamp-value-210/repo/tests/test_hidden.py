import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import clampValue

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(clampValue(0, -5, 5), 0)

    def test_invalid_range_raises(self):
        with self.assertRaises(ValueError):
            clampValue(4, 9, 1)



if __name__ == "__main__":
    unittest.main()
