from llvmlite import ir

from numba.core import cgutils, types
from numba.core.extending import intrinsic, overload
from numba.misc.special import likely, unlikely


def _make_expect(expected):
    @intrinsic
    def expect(typingctx, condition):
        def codegen(context, builder, signature, args):
            pred = context.is_true(builder, signature.args[0], args[0])
            fnty = ir.FunctionType(cgutils.bool_t,
                                   [cgutils.bool_t, cgutils.bool_t])
            fn = cgutils.get_or_insert_function(builder.module, fnty,
                                                "llvm.expect.i1")
            value = cgutils.true_bit if expected else cgutils.false_bit
            return builder.call(fn, [pred, value])
        return types.boolean(condition), codegen
    return expect


_expect_true = _make_expect(True)
_expect_false = _make_expect(False)


@overload(likely, inline="always")
def _ov_likely(condition):
    return lambda condition: _expect_true(condition)


@overload(unlikely, inline="always")
def _ov_unlikely(condition):
    return lambda condition: _expect_false(condition)
