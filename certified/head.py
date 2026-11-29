"""The product of the mesh operator with a vector.

A vector z on the mesh has two components, u and v in the note and left and
right in the programs.  The mesh operator is  z -> S W z, where W holds the
mesh weights and S is the kernel plus the correction left by the eliminated
tail.  The caller supplies the weighted source W z.  The native library
`libhead` computes the kernel sums in integer arithmetic with truncating
divisions, near pairs directly and far pairs through power series of ratio
below .201.  It also returns the moments sum_k w_k z_k (x_k/J)^beta of the
source, from which the tail factors give the correction as two polynomials in
x/J that the library then evaluates at every node.
"""
import ctypes as ct
import math

from fixedpoint import pack_vector, unpack_vector
from plan import HEAD_LIBRARY

FAR_RATIO = .201


class HeadProduct:
    def __init__(self, nodes, cutoff, degree, digits, threads):
        """`nodes` are exact dyadics in increasing order; `degree` is that of the tail's response."""
        self.n = len(nodes)
        self.degree = degree
        self.bits = math.ceil((digits + 36) * math.log2(10)) + 90
        self.stride = (self.bits + 280 + 7) // 8 + 1
        self.far_order = math.ceil((digits + 22) / (-math.log10(FAR_RATIO))) + 5
        library = self.library = ct.CDLL(str(HEAD_LIBRARY))
        integer, unsigned, data, pointer = ct.c_int, ct.c_ulong, ct.c_char_p, ct.c_void_p
        library.head_create.argtypes = [integer, integer, integer, integer, ct.POINTER(unsigned),
                                        ct.POINTER(integer), unsigned, integer]
        library.head_create.restype = pointer
        library.head_product.argtypes = [pointer, data, integer, pointer, pointer]
        library.head_potential.argtypes = [pointer, data, integer, pointer]
        library.head_free.argtypes = [pointer]
        library.head_product.restype = library.head_potential.restype = library.head_free.restype = None
        mantissas, exponents = zip(*(v.mid().man_exp() for v in nodes))
        cutoff_mantissa, cutoff_exponent = cutoff.mid().man_exp()
        assert max(mantissas) < 2 ** 64
        n = self.n
        self.handle = library.head_create(n, self.far_order, degree, threads, (unsigned * n)(*map(int, mantissas)),
                                          (integer * n)(*map(int, exponents)), int(cutoff_mantissa),
                                          int(cutoff_exponent))
        self.out = ct.create_string_buffer(2 * n * self.stride)
        self.moments = ct.create_string_buffer(2 * (degree + 1) * self.stride)
        self.samples = {}

    def apply(self, left, right, tail, sample_indices=()):
        """(S W z) for the weighted source W z = (left, right).

        For each index in `sample_indices` the kernel sums alone, before the
        tail's correction, are kept in `self.samples` for an independent check.
        """
        n, p, bits, stride = self.n, self.degree, self.bits, self.stride
        self.library.head_product(self.handle, pack_vector(left + right, bits, stride), stride, self.out,
                                  self.moments)
        kernel_sums = unpack_vector(self.out, 2 * n, bits, stride)
        if sample_indices:
            self.samples = {i: (kernel_sums[i], kernel_sums[n + i]) for i in sample_indices}
        moments = unpack_vector(self.moments, 2 * (p + 1), bits, stride)
        polynomials = tail.response([moments[:p + 1], moments[p + 1:]])
        coefficients = [polynomial[i] for polynomial in polynomials for i in range(p + 1)]
        self.library.head_potential(self.handle, pack_vector(coefficients, bits, stride), stride, self.out)
        correction = unpack_vector(self.out, 2 * n, bits, stride)
        return [(x + y).mid() for x, y in zip(kernel_sums, correction)]

    def close(self):
        self.library.head_free(self.handle)
        self.handle = None
