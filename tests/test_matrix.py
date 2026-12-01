from typing import List
import unittest

from utils import (
    MatrixSequentially,
    MatrixThreading, 
    MatrixParallel,
    MatrixBase
)


class TestMatrixOperations(unittest.TestCase):
    def setUp(self):
        self.modes: List[MatrixBase] = [
            MatrixSequentially(),
            MatrixThreading(),
            MatrixParallel()
        ]

        self.A = [[1,4], [5,2]]
        self.B = [[2,1], [9,5]]

    def test_addition(self):
        expected = [[3,5], [14,7]] 

        for mode in self.modes:
            with self.subTest(mode=type(mode).__name__):
                self.assertEqual(mode.addition(self.A, self.B), expected)

    def test_multiplication(self):
        expected = [[38,21], [28,15]]

        for mode in self.modes:
            with self.subTest(mode=type(mode).__name__):
                self.assertEqual(
                    mode.multiplication(self.A, self.B), expected
                ) 

    def test_addition_dimension_mismatch_raises(self):
        wrong_B = [[5,1,2]]

        for mode in self.modes:
            with self.subTest(mode=type(mode).__name__):
                with self.assertRaises(ValueError):
                    mode.addition(self.A, wrong_B)

    def test_multiplication_dimension_mismatch_raise(self):
        cases = [
            ("too_few_rows", [5,2,1]),
            ("too_many_rows", [[1,2], [3,4], [5,6]]),
            ("empty", [])
        ]

        for mode in self.modes:
            for label, wrong_B in cases:
                with self.subTest(mode=type(mode).__name__, case=label):
                    with self.assertRaises(ValueError):
                        mode.multiplication(self.A, wrong_B)


if __name__ == "__main__":
    unittest.main(
        verbosity=2
    )