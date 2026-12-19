import re

import numpy as np

from numba import jit, likely, unlikely
from numba.tests.support import TestCase
import unittest


def make_branch(hint):
    @jit
    def branch(condition, out):
        if hint(condition):
            out[0] = 1
        return out[0]
    return branch


class TestBranchHints(TestCase):

    def test_interpreter(self):
        for hint in (likely, unlikely):
            for value in (True, False, 0, 3, 0.0, 2.5, [], [1]):
                self.assertIs(hint(value), bool(value))

    def test_result(self):
        for hint in (likely, unlikely):
            branch = make_branch(hint)
            for value in (True, False, 0, 3, 0.0, 2.5):
                self.assertEqual(branch(value, np.zeros(1)),
                                 branch.py_func(value, np.zeros(1)))

    def expected_weights(self, hint):
        # the weights llvm.expect left on the branch of the hinted test
        branch = make_branch(hint)
        branch(3, np.zeros(1))
        llvm_ir = branch.inspect_llvm(branch.signatures[0])
        pattern = r'!"branch_weights", !"expected", i32 (\d+), i32 (\d+)'
        self.assertRegex(llvm_ir, pattern)
        weights = re.search(pattern, llvm_ir).groups()
        return tuple(int(weight) for weight in weights)

    def test_branch_weights(self):
        # The optimizer may invert the test, so the order of the weights is
        # not fixed: the two hints must weigh the same branch in opposite
        # directions.
        likely_weights = self.expected_weights(likely)
        unlikely_weights = self.expected_weights(unlikely)
        self.assertNotEqual(likely_weights[0], likely_weights[1])
        self.assertEqual(likely_weights, unlikely_weights[::-1])


if __name__ == "__main__":
    unittest.main()
