from unittest.mock import patch
import unittest
import sys

from utils import options


N = 64


class TestOptions(unittest.TestCase):
    def test_required_args_and_defaults(self):
        commands = ["cpu_bench.py", "-r", str(N), "-c", str(N)]

        with patch.object(sys, "argv", commands):
            args = options()

        self.assertEqual(args.rows, N)
        self.assertEqual(args.cols, N)

        self.assertEqual(args.op, "add")
        self.assertEqual(args.mode, "sequential")

        self.assertFalse(args.random)
