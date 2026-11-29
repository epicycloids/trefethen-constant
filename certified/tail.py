"""Tail factors: the half line [J, oo) eliminated analytically.

Eliminating the points beyond t from the eigenvalue equation at the shift
lambda leaves, on the points x <= t, the kernel plus a correction.  Writing
S_t for the corrected 2x2 block kernel and F(t, x) = S_t(t, x),

    F(t, x) = K(t, x) + (1/lambda) int_t^oo F(s, t)^T F(s, x) ds,
    S_J(x, y) = K(x, y) + (1/lambda) int_J^oo F(s, x)^T F(s, y) ds.

With xi = x/t the factor has the expansion F(t, x) = t^-2 sum_m (J/t)^m F_m(xi),
and the first equation becomes a recursion that is triangular in m,

    F_m(xi) = (kernel row m)
              + (lambda J)^-1 sum_{i+j=m-1} int_0^1 theta^(m+1) F_i(theta)^T F_j(xi theta) dtheta.

Each F_m is a 2x2 matrix of polynomials of degree P in xi, stored as fixed-point
monomial coefficients, and the integral of theta^(m+1) theta^alpha theta^beta
over [0, 1] is 1/(alpha + beta + m + 2).  The second equation gives the
correction that the tail applies to a vector on the mesh, which the programs
call the response of the tail.  It depends on the vector only through the
moments sum_k w_k z_k (x_k/J)^beta, and it is a polynomial of degree P in x/J.

The arithmetic is done by the native library `libtail`; this module passes it
kernel rows and stores or loads the assembled factors.  Run as a program it
assembles and stores the audited factors of a stage.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from flint import arb, arb_poly, ctx

from fixedpoint import pack_vector, to_fixed, unpack_vector
from kernel_rows import (RATIO_WIDTH, geometry, kernel_rows, precision_gain, read_rows,
                         stride_bytes, working_bits, write_atomically)
from plan import TAIL_LIBRARY, Files, Stage


def load_library():
    library = ct.CDLL(str(TAIL_LIBRARY))
    integer, pointer, data = ct.c_int, ct.c_void_p, ct.c_char_p
    library.tail_create.argtypes = [integer, integer, integer, integer, data, integer]
    library.tail_create.restype = pointer
    library.tail_enable_derivative.argtypes = [pointer]
    library.tail_enable_derivative.restype = None
    library.tail_set_response_scale.argtypes = [pointer, data, integer]
    library.tail_set_response_scale.restype = None
    library.tail_append_row.argtypes = [pointer, integer, data, integer]
    library.tail_append_row.restype = None
    library.tail_response.argtypes = [pointer, data, integer, pointer]
    library.tail_response.restype = None
    library.tail_slope_integral.argtypes = [pointer, data, integer, pointer]
    library.tail_slope_integral.restype = None
    library.tail_moments.argtypes = [integer, integer, integer, ct.POINTER(ct.c_ulong), ct.POINTER(ct.c_int),
                                     ct.c_ulong, integer, data, integer, pointer]
    library.tail_moments.restype = None
    library.tail_export_row.argtypes = [pointer, integer, data]
    library.tail_export_row.restype = integer
    library.tail_import_row.argtypes = [pointer, integer, data]
    library.tail_import_row.restype = integer
    library.tail_maximum_bits.argtypes = [pointer]
    library.tail_maximum_bits.restype = integer
    library.tail_free.argtypes = [pointer]
    library.tail_free.restype = None
    return library


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class TailFactors:
    """The factors F_0..F_M at one shift, held by the native library.

    The three constructors differ in where the kernel rows come from and in
    whether their defect is audited:

        unaudited   rows computed on the fly, for the trial vector;
        assemble    audited rows read from disk, factors written to disk;
        stored      audited factors read back from disk.
    """

    def __init__(self, digits, degree, order, shift, cutoff, threads, audited, differentiated):
        self.degree = degree
        self.order = order
        self.cutoff = arb(cutoff)
        self.bits = working_bits(digits, audited)
        self.stride = stride_bytes(self.bits, degree)
        self.differentiated = differentiated
        self.library = load_library()
        inverse = pack_vector([1 / (shift * self.cutoff)], self.bits, self.stride)
        self.handle = self.library.tail_create(degree, order, self.bits, threads, inverse, self.stride)
        if differentiated:
            self.library.tail_enable_derivative(self.handle)
        scale = pack_vector([1 / (shift * self.cutoff ** 3)], self.bits, self.stride)
        self.library.tail_set_response_scale(self.handle, scale, self.stride)
        self.response_buffer = ct.create_string_buffer(2 * (degree + 1) * self.stride)
        self.row_defect = None

    @property
    def assembly_precision(self):
        """Bits at which kernel rows are prepared for these factors."""
        return self.bits + 2 * self.degree + 150

    def store_key(self, shift):
        """What identifies a set of stored factors, including the shift."""
        key = geometry(self.degree, self.order, self.bits, self.cutoff, RATIO_WIDTH)
        key.update(inverse=str(to_fixed(1 / (shift * self.cutoff), self.bits)), differentiated=self.differentiated)
        return key

    @classmethod
    def unaudited(cls, digits, degree, order, shift, cutoff, threads):
        """Factors from kernel rows computed on the fly, without an error bound."""
        self = cls(digits, degree, order, shift, cutoff, threads, audited=False, differentiated=False)
        with ctx.workprec(self.assembly_precision):
            stream = kernel_rows(degree, order, self.cutoff, arb(1) / 2)
            gain = precision_gain(self.cutoff, degree)
            for m in range(order + 1):
                with ctx.workprec(max(192, self.bits + 225 - m * gain)):
                    row = next(stream)
                    packed = pack_vector(row[0] + row[1], self.bits, self.stride)
                    self.library.tail_append_row(self.handle, m, packed, self.stride)
        return self

    @classmethod
    def assemble(cls, digits, degree, order, shift, cutoff, threads, differentiated, rows_folder, factors_folder):
        """Factors from audited kernel rows on disk; each assembled row is stored."""
        self = cls(digits, degree, order, shift, cutoff, threads, audited=True, differentiated=differentiated)
        with ctx.workprec(self.assembly_precision):
            key = self.store_key(shift)
            factors_folder = Path(factors_folder)
            factors_folder.mkdir(parents=True, exist_ok=True)
            hashes = []
            stored = read_rows(rows_folder, degree, order, self.bits, self.cutoff, RATIO_WIDTH)
            if stored is None:
                raise FileNotFoundError(f"no matching kernel rows in {rows_folder}")
            audit, rows = stored
            self.row_defect = audit.error
            for m, block in enumerate(rows):
                assert len(block) == 2 * (degree + 1) * self.stride
                self.library.tail_append_row(self.handle, m, block, self.stride)
                destination = factors_folder / f"{m:04d}.gmp"
                partial = destination.with_suffix(".partial")
                if self.library.tail_export_row(self.handle, m, os.fsencode(partial)):
                    raise OSError(f"writing factor row {m}")
                os.replace(partial, destination)
                hashes.append(file_digest(destination))
                if m % max(10, (order + 1) // 8) == 0:
                    print("assembled factor row", m, "of", order, flush=True)
            mantissa, exponent = self.row_defect.upper().man_exp()
            assert len(hashes) == order + 1
            manifest = {"geometry": key, "defect_upper": [str(mantissa), int(exponent)], "sha256": hashes}
            write_atomically(factors_folder / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
        return self

    @classmethod
    def stored(cls, digits, degree, order, shift, cutoff, threads, differentiated, factors_folder):
        """Audited factors read back from disk, with the defect bound of their rows."""
        self = cls(digits, degree, order, shift, cutoff, threads, audited=True, differentiated=differentiated)
        with ctx.workprec(self.assembly_precision):
            key = self.store_key(shift)
            factors_folder = Path(factors_folder)
            manifest = json.loads((factors_folder / "manifest.json").read_text())
            if manifest["geometry"] != key:
                raise ValueError(f"the factors in {factors_folder} were assembled for other parameters")
            if len(manifest["sha256"]) != order + 1:
                raise ValueError("incomplete factor index")
            for m, expected in enumerate(manifest["sha256"]):
                path = factors_folder / f"{m:04d}.gmp"
                if file_digest(path) != expected or self.library.tail_import_row(self.handle, m, os.fsencode(path)):
                    raise ValueError(f"factor row {m} is damaged")
            mantissa, exponent = manifest["defect_upper"]
            self.row_defect = arb((int(mantissa), exponent))
        return self

    def maximum_bits(self):
        """Bit length of the largest stored coefficient, as an integer."""
        return self.library.tail_maximum_bits(self.handle)

    def response(self, moments):
        """The two polynomials in x/J that the tail returns for the given source moments."""
        packed = pack_vector(moments[0] + moments[1], self.bits, self.stride)
        self.library.tail_response(self.handle, packed, self.stride, self.response_buffer)
        data = unpack_vector(self.response_buffer, 2 * (self.degree + 1), self.bits, self.stride)
        return [arb_poly(data[:self.degree + 1]), arb_poly(data[self.degree + 1:])]

    def close(self):
        if self.handle:
            self.library.tail_free(self.handle)
            self.handle = None


def main():
    parser = argparse.ArgumentParser(description="Assemble and store the audited tail factors of a stage.")
    parser.add_argument("stage", type=Path)
    parser.add_argument("--slope", action="store_true", help="the differentiated factors for the slope")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    stage = Stage.load(args.stage)
    files = Files(args.stage)
    ctx.dps = stage.shift_digits
    cutoff = stage.cutoff
    shift = arb(stage.seed).mid()
    if args.slope:
        digits = stage.slope_digits
        degree, order = stage.slope_tail
        rows, factors = files.slope_kernel_rows, files.slope_factors
    else:
        digits = stage.digits
        degree, order = stage.value_tail
        rows, factors = files.kernel_rows, files.factors
    start = time.monotonic()
    tail = TailFactors.assemble(digits, degree, order, shift, cutoff, args.threads, args.slope, rows, factors)
    tail.close()
    print("stored factors of degree", degree, "and order", order, "in", round(time.monotonic() - start, 1),
          "seconds", flush=True)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
