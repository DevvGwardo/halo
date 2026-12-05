import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import distinctWords

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(distinctWords('Same same'), 1)

    def test_case_1(self):
        self.assertEqual(distinctWords('up down left right'), 4)

    def test_case_2(self):
        self.assertEqual(distinctWords('Ha HA ha'), 1)



if __name__ == "__main__":
    unittest.main()
