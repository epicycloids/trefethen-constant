// The kernel sums over the mesh, in integer arithmetic with truncating
// divisions.
//
// Nodes are dyadic numbers x = m 2^e, sorted and grouped by g = floor(log2 x)
// into octaves [2^g, 2^(g+1)), which the code calls bands.  For a source
// vector with left and right components the product has
//
//   left(x)  = sum_y right(y) a(x, y),   a(x, y) = 2 / ((x+y)^2 - x - 3y + 2),
//   right(x) = sum_y left(y)  a(y, x),   a(y, x) = 2 / ((x+y)^2 - 3x - y + 2).
//
// Sources within three bands of the target are summed directly, one division
// each.  Sources at least four bands below enter through the moments
// sum_y v(y) (y/2^s)^k, where 2^s is the upper edge of the highest such band.
// Sources at least four bands above enter through sum_y v(y) (2^s/y)^(k+2),
// where 2^s is the lower edge of the lowest such band.  Both kernels are then
// power series in the small ratio, summed by a backward recurrence.
//
// Vectors are fixed-point integers over 2^bits, one sign byte followed by the
// magnitude in little-endian order.
#include <gmp.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

struct Z {
    mpz_t v;
    Z() { mpz_init(v); }
    ~Z() { mpz_clear(v); }
    Z(const Z& a) { mpz_init_set(v, a.v); }
    Z(Z&& a) noexcept { mpz_init(v); mpz_swap(v, a.v); }
    Z& operator=(const Z& a) { mpz_set(v, a.v); return *this; }
};
using Vec = std::vector<Z>;
using Pair = std::array<Vec, 2>;

static void readz(Z& z, const unsigned char* p, int len) {
    mpz_import(z.v, len - 1, -1, 1, 0, 0, p + 1);
    if (*p) mpz_neg(z.v, z.v);
}

static void writez(unsigned char* p, int len, const Z& z) {
    if (mpz_sizeinbase(z.v, 2) > size_t(8 * (len - 1))) std::abort();
    std::memset(p, 0, len);
    *p = mpz_sgn(z.v) < 0;
    size_t n;
    mpz_export(p + 1, &n, -1, 1, 0, 0, z.v);
}

// A node x = m 2^e in band g.  `scaled` is x 2^t for the common scale t that
// makes every node an integer; `small` is x itself when x is an integer below
// 2^30, and zero otherwise.
struct Node {
    unsigned long m;
    int e, g;
    Z scaled;
    unsigned long small = 0;
};

// A band of consecutive nodes [start, end) sharing g.  `lower` is the last
// band at least four below, `upper` the first band at least four above.  After
// accumulation, lm holds the moments of all sources up to and including this
// band and rm those of all sources from this band on.
struct Band {
    int g, start, end, lower = -1, upper = -1;
    Pair lm, rm;
};

struct Geometry {
    int n, h, p, threads, t;
    unsigned long jm;
    int je;
    std::vector<Node> x;
    std::vector<Band> bands;

    // h is the order of the far series, p the degree of the tail's response
    // polynomials, and J = jm 2^je the cutoff.
    Geometry(int N, int H, int P, int nthreads, const unsigned long* mant, const int* exp, unsigned long jm_, int je_)
        : n(N), h(std::max(H, P)), p(P), threads(nthreads), t(0), jm(jm_), je(je_), x(n) {
        for (int i = 0; i < n; i++) t = std::max(t, -exp[i]);
        for (int i = 0; i < n; i++) {
            Node& v = x[i];
            v.m = mant[i];
            v.e = exp[i];
            v.g = 63 - __builtin_clzl(v.m) + v.e;
            mpz_set_ui(v.scaled.v, v.m);
            mpz_mul_2exp(v.scaled.v, v.scaled.v, v.e + t);
            if (v.e >= 0 && v.g < 30) v.small = v.m << v.e;
            if (bands.empty() || bands.back().g != v.g) {
                Band b;
                b.g = v.g;
                b.start = i;
                b.end = i;
                bands.push_back(std::move(b));
            }
            bands.back().end = i + 1;
        }
        for (Band& b : bands) {
            for (int s = 0; s < 2; s++) {
                b.lm[s].resize(h + 1);
                b.rm[s].resize(h + 1);
            }
            for (int j = 0; j < (int)bands.size(); j++) {
                if (bands[j].g <= b.g - 4) b.lower = j;
                if (b.upper < 0 && bands[j].g >= b.g + 4) b.upper = j;
            }
        }
    }

    // lm[s][k] = sum v (x/2^(g+1))^k and rm[s][k] = sum v (2^g/x)^(k+2) over the band.
    void source_moments(Band& b, const Pair& xs) {
        for (int s = 0; s < 2; s++)
            for (int a = 0; a <= h; a++) {
                mpz_set_ui(b.lm[s][a].v, 0);
                mpz_set_ui(b.rm[s][a].v, 0);
            }
        for (int j = b.start; j < b.end; j++)
            for (int s = 0; s < 2; s++) {
                const Node& v = x[j];
                Z lo, hi;
                mpz_set(lo.v, xs[s][j].v);
                mpz_set(hi.v, lo.v);
                for (int k = 0; k < 2; k++) {
                    mpz_mul_2exp(hi.v, hi.v, b.g - v.e);
                    mpz_tdiv_q_ui(hi.v, hi.v, v.m);
                }
                for (int k = 0; k <= h; k++) {
                    if (mpz_sgn(lo.v)) {
                        mpz_add(b.lm[s][k].v, b.lm[s][k].v, lo.v);
                        mpz_mul_ui(lo.v, lo.v, v.m);
                        mpz_tdiv_q_2exp(lo.v, lo.v, b.g + 1 - v.e);
                    }
                    if (mpz_sgn(hi.v)) {
                        mpz_add(b.rm[s][k].v, b.rm[s][k].v, hi.v);
                        mpz_mul_2exp(hi.v, hi.v, b.g - v.e);
                        mpz_tdiv_q_ui(hi.v, hi.v, v.m);
                    } else if (!mpz_sgn(lo.v)) {
                        break;
                    }
                }
            }
    }

    // Number of terms of the far series kept for a target row.  The ratio of
    // the series depends on where the row sits in its band; `num/den` bounds
    // that ratio from the leading bits of the row's mantissa, and the table
    // gives a fraction of h that keeps the truncated remainder below that of
    // h terms at ratio .201: for every listed bound q, q^(fraction/1000) < .201.
    // Appendix C of the note tabulates the seven values.
    int row_degree(const Node& row, bool small) const {
        if (row.g < 4) return h;
        int ml = 63 - __builtin_clzl(row.m);
        int bucket = ml >= 3 ? int(row.m >> (ml - 3)) - 8 : int(row.m << (3 - ml)) - 8;
        int lower = row.g >= 15 ? 990 : row.g >= 10 ? 950 : row.g >= 6 ? 800 : 625;
        int upper = row.g >= 15 ? 1010 : row.g >= 10 ? 1050 : row.g >= 6 ? 1200 : 1600;
        int num = small ? 1000000 : upper * (9 + bucket);
        int den = small ? lower * (8 + bucket) : 128;
        constexpr int cut[] = {67, 80, 100, 115, 134, 150, 170};
        constexpr int fraction[] = {600, 640, 700, 745, 800, 850, 910};
        for (int i = 0; i < 7; i++)
            if (num <= cut[i] * den) return std::min(h, (h * fraction[i] + 999) / 1000 + 3);
        return h;
    }

    // Add to val the far contribution to one row from the moments mom of
    // sources scaled by 2^g.  As a function of the source y the denominator is
    // y^2 + (2x - a) y + (x^2 - b x + 2), with (a, b) = (3, 1) for the left
    // output and (1, 3) for the right.  For sources below (`small`) the kernel
    // is a power series in y/2^g; for sources above, 1/y^2 times a power series
    // in 2^g/y.  Either way the coefficients obey a three-term recurrence, and
    // the sum against the moments is evaluated backward.
    void far(Z& val, const Vec& mom, const Node& row, int g, bool small, int side) {
        int a = (side == 0 ? 3 : 1), b = (side == 0 ? 1 : 3), rt = std::max(0, -row.e), v = rt + g;
        Z den0, lin, shift, one, two, tmp, z, coord;
        mpz_set_ui(coord.v, row.m);
        mpz_mul_2exp(coord.v, coord.v, row.e + rt);
        // den0 = 4^rt (x^2 - b x + 2)
        mpz_mul(den0.v, coord.v, coord.v);
        mpz_mul_2exp(tmp.v, coord.v, rt);
        mpz_submul_ui(den0.v, tmp.v, b);
        mpz_set_ui(tmp.v, 2);
        mpz_mul_2exp(tmp.v, tmp.v, 2 * rt);
        mpz_add(den0.v, den0.v, tmp.v);
        // lin = 4^rt 2^g (2x - a)
        mpz_mul_2exp(lin.v, coord.v, 1);
        mpz_set_ui(tmp.v, a);
        mpz_mul_2exp(tmp.v, tmp.v, rt);
        mpz_sub(lin.v, lin.v, tmp.v);
        mpz_mul_2exp(lin.v, lin.v, v);
        for (int k = row_degree(row, small); k >= 0; k--) {
            mpz_mul(tmp.v, lin.v, one.v);
            if (small) {
                mpz_mul_2exp(shift.v, two.v, 2 * v);
                mpz_add(tmp.v, tmp.v, shift.v);
                mpz_tdiv_q(tmp.v, tmp.v, den0.v);
            } else {
                mpz_addmul(tmp.v, den0.v, two.v);
                mpz_tdiv_q_2exp(tmp.v, tmp.v, 2 * v);
            }
            mpz_sub(z.v, mom[k].v, tmp.v);
            mpz_swap(two.v, one.v);
            mpz_swap(one.v, z.v);
        }
        if (small) {
            mpz_mul_2exp(one.v, one.v, 2 * rt + 1);
            mpz_tdiv_q(one.v, one.v, den0.v);
        } else {
            mpz_mul_2exp(one.v, one.v, 1);
            mpz_tdiv_q_2exp(one.v, one.v, 2 * g);
        }
        mpz_add(val.v, val.v, one.v);
    }

    // out receives the product; tailmom receives the moments sum v (x/J)^k,
    // k <= p, of the two source components, which the tail's response needs.
    void apply(const unsigned char* in, int len, unsigned char* out, unsigned char* tailmom) {
        Pair xs = {Vec(n), Vec(n)}, sc = {Vec(n), Vec(n)};
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < n; i++) {
                readz(xs[s][i], in + size_t(s * n + i) * len, len);
                mpz_mul_2exp(sc[s][i].v, xs[s][i].v, 2 * t + 1);
            }
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int j = 0; j < (int)bands.size(); j++) source_moments(bands[j], xs);
        // Accumulate: lm over all lower bands, rm over all higher bands.
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int k = 0; k <= h; k++) {
            Z v;
            for (int j = 1; j < (int)bands.size(); j++)
                for (int s = 0; s < 2; s++) {
                    mpz_tdiv_q_2exp(v.v, bands[j - 1].lm[s][k].v, k * (bands[j].g - bands[j - 1].g));
                    mpz_add(bands[j].lm[s][k].v, bands[j].lm[s][k].v, v.v);
                }
            for (int j = (int)bands.size() - 2; j >= 0; j--)
                for (int s = 0; s < 2; s++) {
                    mpz_tdiv_q_2exp(v.v, bands[j + 1].rm[s][k].v, (k + 2) * (bands[j + 1].g - bands[j].g));
                    mpz_add(bands[j].rm[s][k].v, bands[j].rm[s][k].v, v.v);
                }
        }
        // Moments about the cutoff.  The last band's upper edge may exceed J, so
        // its nodes are taken directly at J and the accumulated moments of the
        // bands below it are rescaled.
        Band& last = bands.back();
        Pair rem = {Vec(p + 1), Vec(p + 1)};
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int s = 0; s < 2; s++) {
            for (int i = last.start; i < n; i++) {
                Z v;
                mpz_set(v.v, xs[s][i].v);
                for (int k = 0; k <= p && mpz_sgn(v.v); k++) {
                    mpz_add(rem[s][k].v, rem[s][k].v, v.v);
                    mpz_mul_ui(v.v, v.v, x[i].m);
                    int shift = x[i].e - je;
                    if (shift >= 0) mpz_mul_2exp(v.v, v.v, shift);
                    else mpz_tdiv_q_2exp(v.v, v.v, -shift);
                    mpz_tdiv_q_ui(v.v, v.v, jm);
                }
            }
            if (bands.size() > 1) {
                const auto& prev = bands[bands.size() - 2];
                Z numer, denom, tmp;
                mpz_set_ui(denom.v, 1);
                for (int k = 0; k <= p; k++) {
                    mpz_set(numer.v, prev.lm[s][k].v);
                    int shift = (prev.g + 1 - je) * k;
                    if (shift >= 0) mpz_mul_2exp(numer.v, numer.v, shift);
                    else mpz_tdiv_q_2exp(numer.v, numer.v, -shift);
                    mpz_tdiv_q(tmp.v, numer.v, denom.v);
                    mpz_add(rem[s][k].v, rem[s][k].v, tmp.v);
                    mpz_mul_ui(denom.v, denom.v, jm);
                }
            }
            for (int k = 0; k <= p; k++) writez(tailmom + (size_t(s) * (p + 1) + k) * len, len, rem[s][k]);
        }
        std::vector<int> owner(n);
        for (int k = 0; k < (int)bands.size(); k++)
            for (int i = bands[k].start; i < bands[k].end; i++) owner[i] = k;
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
        for (int i = 0; i < n; i++) {
            Band& band = bands[owner[i]];
            const Node& r = x[i];
            int lb = band.lower < 0 ? 0 : bands[band.lower].end;
            int ub = band.upper < 0 ? n : bands[band.upper].start;
            Z ans[2], d, sum, dl, dr, tmp, v;
            for (int j = lb; j < ub; j++) {
                const Node& c = x[j];
                if (r.small && c.small) {
                    // Both integers: the entries are 1/(binom(r+c-1, 2) + r) and 1/(binom(r+c-1, 2) + c).
                    unsigned long z = r.small + c.small - 1, tri = z * (z - 1) / 2;
                    mpz_tdiv_q_ui(v.v, xs[1][j].v, tri + r.small);
                    mpz_add(ans[0].v, ans[0].v, v.v);
                    mpz_tdiv_q_ui(v.v, xs[0][j].v, tri + c.small);
                    mpz_add(ans[1].v, ans[1].v, v.v);
                    continue;
                }
                // d = 4^t ((x+y)^2 - (x+y) + 2); dl and dr are the two denominators times 4^t.
                mpz_add(sum.v, r.scaled.v, c.scaled.v);
                mpz_mul(d.v, sum.v, sum.v);
                mpz_mul_2exp(tmp.v, sum.v, t);
                mpz_sub(d.v, d.v, tmp.v);
                mpz_set_ui(tmp.v, 2);
                mpz_mul_2exp(tmp.v, tmp.v, 2 * t);
                mpz_add(d.v, d.v, tmp.v);
                mpz_mul_2exp(tmp.v, c.scaled.v, t + 1);
                mpz_sub(dl.v, d.v, tmp.v);
                mpz_mul_2exp(tmp.v, r.scaled.v, t + 1);
                mpz_sub(dr.v, d.v, tmp.v);
                mpz_tdiv_q(v.v, sc[1][j].v, dl.v);
                mpz_add(ans[0].v, ans[0].v, v.v);
                mpz_tdiv_q(v.v, sc[0][j].v, dr.v);
                mpz_add(ans[1].v, ans[1].v, v.v);
            }
            for (int s = 0; s < 2; s++) {
                if (band.lower >= 0) {
                    const auto& b = bands[band.lower];
                    far(ans[s], b.lm[1 - s], r, b.g + 1, true, s);
                }
                if (band.upper >= 0) {
                    const auto& b = bands[band.upper];
                    far(ans[s], b.rm[1 - s], r, b.g, false, s);
                }
                writez(out + size_t(s * n + i) * len, len, ans[s]);
            }
        }
    }

    // Evaluate the two response polynomials at x/J for every node.  A node
    // far below the cutoff needs only as many terms as its ratio leaves above
    // the last stored bit.
    void potential(const unsigned char* in, int len, unsigned char* out) {
        Pair pol = {Vec(p + 1), Vec(p + 1)};
        for (int s = 0; s < 2; s++)
            for (int a = 0; a <= p; a++) readz(pol[s][a], in + (size_t(s) * (p + 1) + a) * len, len);
        int maxbits[2] = {0, 0};
        for (int s = 0; s < 2; s++)
            for (auto& c : pol[s]) maxbits[s] = std::max(maxbits[s], int(mpz_sizeinbase(c.v, 2)));
        int jg = 63 - __builtin_clzl(jm) + je;
        int guard = 6;
        for (int k = p + 1; k; k >>= 1) ++guard;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < n; i++)
            for (int s = 0; s < 2; s++) {
                int gap = jg - x[i].g - 1;
                int order = gap > 0 ? std::min(p, (maxbits[s] + guard + gap - 1) / gap) : p;
                Z v;
                for (int a = order; a >= 0; a--) {
                    mpz_mul_ui(v.v, v.v, x[i].m);
                    int shift = x[i].e - je;
                    if (shift >= 0) mpz_mul_2exp(v.v, v.v, shift);
                    else mpz_tdiv_q_2exp(v.v, v.v, -shift);
                    mpz_tdiv_q_ui(v.v, v.v, jm);
                    mpz_add(v.v, v.v, pol[s][a].v);
                }
                writez(out + size_t(s * n + i) * len, len, v);
            }
    }
};

extern "C" {

void* head_create(int n, int far_order, int response_degree, int threads, const unsigned long* mant,
                  const int* exps, unsigned long jm, int je) {
    return new Geometry(n, far_order, response_degree, threads, mant, exps, jm, je);
}

void head_product(void* ptr, const unsigned char* in, int len, unsigned char* out, unsigned char* moments) {
    static_cast<Geometry*>(ptr)->apply(in, len, out, moments);
}

void head_potential(void* ptr, const unsigned char* coeff, int len, unsigned char* out) {
    static_cast<Geometry*>(ptr)->potential(coeff, len, out);
}

void head_free(void* ptr) { delete static_cast<Geometry*>(ptr); }

}
