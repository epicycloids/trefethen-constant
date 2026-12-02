"""Series for the far block: the experiment of section 4 of the note.

The unknowns with index above n are eliminated exactly, which adds the
correction H12 (lam I - H22)^(-1) H21 to the dilation H11 of the section A_n.
Here the inverse is replaced by m terms of its Neumann series, and the far
block is cut off at N, which stands in for infinity.  For each n the script
prints the norm of the far block, the bound 1/(sqrt(6) (n - 1)), and the
error of the root of g against ||A_N||.

Double precision.  Run with: python3 far_series.py
"""

import numpy as np

N = 3000                      # stand-in for infinity
CUTS = (25, 50, 100, 200)     # values of n
TERMS = 4                     # m = 0, ..., TERMS - 1


def section(size):
    """Leading block of A, with a_jk = 1 / (b_{j+k} - k), b_l = 1 + l(l-1)/2."""
    j = np.arange(1, size + 1)[:, None]
    k = np.arange(1, size + 1)[None, :]
    return 1.0 / (1 + (j + k) * (j + k - 1) / 2 - k)


def root_of_g(matrix_at):
    """Root of g for the finite matrix S(lam) = matrix_at(lam).

    The first unknown is u_1 = 1.  All rows of S f = lam f but the first are
    solved, and g is the amount by which the first row fails.  The slope used
    is 1 + |x|^2, which leaves out the dependence of S on lam; the iteration
    is then slower than Newton's method and has the same limit.
    """
    lam = 1.27
    for _ in range(50):
        S = matrix_at(lam)
        x = np.linalg.solve(lam * np.eye(len(S) - 1) - S[1:, 1:], S[1:, 0])
        g = lam - S[0, 0] - S[0, 1:] @ x
        if abs(g) < 4e-16:
            break
        lam -= g / (1 + x @ x)
    return lam


def main():
    A = section(N)
    reference = np.linalg.norm(A, 2)
    print(f"||A_N|| for N = {N}: {reference:.15f}")
    print("   n  ||A22||   bound    " + "".join(f"m = {m}    " for m in range(TERMS)))
    for n in CUTS:
        A11, A12, A21, A22 = A[:n, :n], A[:n, n:], A[n:, :n], A[n:, n:]
        f = N - n
        zero = np.zeros
        H11 = np.block([[zero((n, n)), A11], [A11.T, zero((n, n))]])
        H12 = np.block([[zero((n, f)), A12], [A21.T, zero((n, f))]])
        # terms[i] = H12 H22^i H21, with H22 (p; q) = (A22 q; A22^T p)
        X = H12.T.copy()
        terms = []
        for _ in range(TERMS - 1):
            terms.append(H12 @ X)
            X = np.vstack([A22 @ X[f:], A22.T @ X[:f]])
        errors = []
        for m in range(TERMS):
            def S(lam, m=m):
                return H11 + sum(terms[i] / lam ** (i + 1) for i in range(m))
            errors.append(reference - root_of_g(S))
        norm22 = np.linalg.norm(A22, 2)
        bound = 1 / (np.sqrt(6) * (n - 1))
        print(f"{n:4d}  {norm22:.4f}   {bound:.4f}   "
              + "  ".join(f"{e:.1e}" for e in errors))
        if n == CUTS[0]:
            # Check: with the exact inverse the root is ||A_N|| itself.
            H22 = np.block([[zero((f, f)), A22], [A22.T, zero((f, f))]])
            def S_exact(lam):
                return H11 + H12 @ np.linalg.solve(lam * np.eye(2 * f) - H22, H12.T)
            print(f"      check, exact inverse at n = {n}: "
                  f"error {reference - root_of_g(S_exact):.1e}")


if __name__ == "__main__":
    main()
