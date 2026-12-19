Add ``numba.likely`` and ``numba.unlikely`` branch hints
--------------------------------------------------------

The new functions :func:`numba.likely` and :func:`numba.unlikely` tell the
compiler which outcome of a test to expect, through ``llvm.expect``. Both
return ``bool(condition)``, in the interpreter as in compiled code.
