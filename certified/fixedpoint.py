"""Fixed-point numbers as the native libraries exchange them.

A real x is represented by the integer floor(x 2^bits).  In the byte buffers
passed to the libraries each integer occupies `stride` bytes: one sign byte
followed by the magnitude in little-endian order.
"""
from flint import arb


def to_fixed(x, bits):
    """The integer floor(m 2^bits), where m is the midpoint of the ball x."""
    mantissa, exponent = x.mid().man_exp()
    if exponent + bits >= 0:
        return int(mantissa) << (int(exponent) + bits)
    return int(mantissa) >> (-int(exponent) - bits)


def pack(value, stride):
    """One signed integer as `stride` bytes."""
    return (b"\1" if value < 0 else b"\0") + abs(value).to_bytes(stride - 1, "little")


def pack_vector(values, bits, stride):
    """A list of balls as consecutive fixed-point integers."""
    return b"".join(pack(to_fixed(x, bits), stride) for x in values)


def unpack_vector(buffer, count, bits, stride):
    """The exact dyadic numbers stored in `buffer`."""
    view = memoryview(buffer).cast("B")
    values = []
    for i in range(count):
        start = i * stride
        magnitude = int.from_bytes(view[start + 1:start + stride], "little")
        values.append(arb((-magnitude if view[start] else magnitude, -bits)))
    return values
