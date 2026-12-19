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

    def test_branch_weights(self):
        for hint in (likely, unlikely):
            branch = make_branch(hint)
            branch(3, np.zeros(1))
            llvm_ir = branch.inspect_llvm(branch.signatures[0])
            self.assertIn('!{!"branch_weights", !"expected"', llvm_ir)


if __name__ == "__main__":
    unittest.main()
