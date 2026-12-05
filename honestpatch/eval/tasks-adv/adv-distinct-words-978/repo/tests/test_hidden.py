import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from solution import distinctWords

import unittest


class Tests(unittest.TestCase):
    def test_case_0(self):
        self.assertEqual(distinctWords('End. end, end!'), 1)

    def test_case_1(self):
        self.assertEqual(distinctWords('to be or not to be'), 4)

    def test_case_2(self):
        self.assertEqual(distinctWords('9 9 8'), 2)



if __name__ == "__main__":
    unittest.main()
