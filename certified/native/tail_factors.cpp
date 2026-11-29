// Tail factors in fixed-point integer arithmetic.
//
// Every number is an integer numerator over 2^bits.  The factor of the
// eliminated half line is F(t, x) = t^-2 sum_m (J/t)^m F_m(x/t), where each
// F_m is a 2x2 matrix of polynomials of degree p, stored as monomial
// coefficients in row-major order.  With F_m[a] the coefficient of (x/t)^a,
// the factors satisfy
//
//   F_m[a] = (kernel row m)[a] + sum_{k+l=m-1} E_k[m+1+a]^T F_l[a],
//   E_k[n] = (lambda J)^-1 sum_b F_k[b] / (n + b + 1),
//
// where ^T is the 2x2 transpose.  The moments E_k[n], for all n at once, are
// coefficients of one polynomial product of F_k with the sequence 1/(n+1).
//
// With derivatives enabled the library also carries D_m = -lambda dF_m/dlambda,
// which obeys the differentiated recursion
//
//   D_m[a] = sum_{k+l=m-1} ( G_k[m+1+a]^T F_l[a] + E_k[m+1+a]^T D_l[a] ),
//
// where G_k holds the moments of F_k + D_k.
//
// All divisions truncate toward zero.  The Python callers bound the effect.
#include <gmp.h>
#include <flint/fmpz.h>
#include <flint/fmpz_poly.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

struct Mp {
    mpz_t x;
    Mp() { mpz_init(x); }
    ~Mp() { mpz_clear(x); }
    Mp(const Mp& y) { mpz_init_set(x, y.x); }
    Mp(Mp&& y) noexcept { mpz_init(x); mpz_swap(x, y.x); }
    Mp& operator=(const Mp& y) { mpz_set(x, y.x); return *this; }
    Mp& operator=(Mp&& y) noexcept { mpz_swap(x, y.x); return *this; }
};
using V = std::vector<Mp>;
using Row = std::array<V, 4>;

// The integer with its lowest `limbs` limbs dropped, as a read-only view.
static mpz_srcptr upper_view(__mpz_struct& view, mpz_srcptr original, int limbs) {
    if (!limbs) return original;
    mp_size_t size = mpz_size(original);
    mp_size_t left = std::max<mp_size_t>(0, size - limbs);
    const mp_limb_t* data = mpz_limbs_read(original);
    if (left) data += limbs;
    return mpz_roinit_n(&view, data, mpz_sgn(original) < 0 ? -left : left);
}

static int row_bits(const Row& row) {
    int b = 0;
    for (const auto& v : row)
        for (const auto& x : v) b = std::max(b, int(mpz_sizeinbase(x.x, 2)));
    return b;
}

struct Poly {
    fmpz_poly_t p;
    Poly() { fmpz_poly_init(p); }
    ~Poly() { fmpz_poly_clear(p); }
    Poly(const Poly&) = delete;
};

// One sign byte, then the magnitude in little-endian order.
static void from_bytes(Mp& v, const unsigned char* p, int n) {
    mpz_import(v.x, n - 1, -1, 1, 0, 0, p + 1);
    if (*p) mpz_neg(v.x, v.x);
}

static bool to_bytes(unsigned char* p, int n, const Mp& v) {
    size_t count = 0;
    if (mpz_sizeinbase(v.x, 2) > size_t(8 * (n - 1))) return false;
    std::fill(p, p + n, 0);
    *p = mpz_sgn(v.x) < 0;
    mpz_export(p + 1, &count, -1, 1, 0, 0, v.x);
    return true;
}

// out[i] = scale / (i + shift) for i < count.
static void reciprocal(Poly& out, int count, int shift, const Mp& scale) {
    fmpz_t v;
    fmpz_init(v);
    Mp w;
    for (int i = 0; i < count; i++) {
        mpz_tdiv_q_ui(w.x, scale.x, i + shift);
        fmpz_set_mpz(v, w.x);
        fmpz_poly_set_coeff_fmpz(out.p, i, v);
    }
    fmpz_clear(v);
}

// out[i] = (sum_b vals[b] d[i + b]) / 2^bits for i < count.
static V hankel(const V& vals, const Poly& d, int count, int bits) {
    Poly rev, result;
    fmpz_t v;
    fmpz_init(v);
    int n = vals.size();
    for (int i = 0; i < n; i++) {
        fmpz_set_mpz(v, vals[n - 1 - i].x);
        fmpz_poly_set_coeff_fmpz(rev.p, i, v);
    }
    fmpz_poly_mullow(result.p, rev.p, d.p, n + count - 1);
    V out(count);
    Mp wide;
    for (int i = 0; i < count; i++) {
        const fmpz* value = fmpz_poly_get_coeff_ptr(result.p, n - 1 + i);
        if (value) {
            fmpz_get_mpz(wide.x, value);
            mpz_tdiv_q_2exp(out[i].x, wide.x, bits);
        }
    }
    fmpz_clear(v);
    return out;
}

struct Tail {
    int p, r, bits, threads;
    int max_bits = 0;
    Mp scale, response_scale, moment_scale;
    std::vector<int> fbits, mbits;
    Poly moments_kernel, gram_kernel;
    std::vector<Row> factors, moments, derivatives, derivative_moments;
    bool differentiate = false;

    Tail(int p_, int r_, int bits_, int th)
        : p(p_), r(r_), bits(bits_), threads(th), fbits(r + 1), mbits(r), factors(r + 1), moments(r) {
        mpz_setbit(scale.x, bits);
        reciprocal(gram_kernel, 2 * (p + r) + 1, 3, scale);
    }

    // inv = 2^bits/(lambda J): the stored moments E_k carry this factor.
    void prepare(const Mp& inv) {
        mpz_set(moment_scale.x, inv.x);
        reciprocal(moments_kernel, 2 * p + r + 5, 1, inv);
    }

    void append(int m, const unsigned char* kernel_row, int stride) {
        Row& f = factors[m];
        for (auto& row : f) row.resize(p + 1);
        if (differentiate)
            for (auto& row : derivatives[m]) row.resize(p + 1);
        // Every product in a row has the same binary scale.  Low limbs are
        // dropped from both operands only while their combined effect stays
        // below 1/64 of an output unit.
        int guard = 16;
        for (int t = r + 1; t > 0; t >>= 1) ++guard;
        int common = m ? bits / GMP_NUMB_BITS : 0;
        std::vector<int> cm(m), cf(m);
        for (int k = 0; k < m; k++) {
            int l = m - 1 - k;
            cm[k] = std::max(0, bits - fbits[l] - guard) / GMP_NUMB_BITS;
            cf[k] = std::max(0, bits - mbits[k] - guard) / GMP_NUMB_BITS;
            common = std::min(common, cm[k] + cf[k]);
        }
        for (int k = 0; k < m; k++) {
            cm[k] = std::min(cm[k], common);
            cf[k] = common - cm[k];
        }
        int rescale = bits - common * GMP_NUMB_BITS;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int a = 0; a <= p; a++) {
            Mp acc[4], diff[4], tmp;
            for (int k = 0; k < m; k++) {
                int l = m - 1 - k, i = m + 1 + a;
                for (int q = 0; q < 2; q++) {
                    __mpz_struct views[8];
                    auto x = upper_view(views[0], moments[k][2 * q][i].x, cm[k]);
                    auto y = upper_view(views[1], moments[k][2 * q + 1][i].x, cm[k]);
                    auto v = upper_view(views[2], factors[l][2 * q][a].x, cf[k]);
                    auto w = upper_view(views[3], factors[l][2 * q + 1][a].x, cf[k]);
                    mpz_addmul(acc[0].x, x, v);
                    mpz_addmul(acc[1].x, x, w);
                    mpz_addmul(acc[2].x, y, v);
                    mpz_addmul(acc[3].x, y, w);
                    if (differentiate) {
                        const auto& dm = derivative_moments[k];
                        const auto& df = derivatives[l];
                        auto u = upper_view(views[4], dm[2 * q][i].x, cm[k]);
                        auto z = upper_view(views[5], dm[2 * q + 1][i].x, cm[k]);
                        auto h = upper_view(views[6], df[2 * q][a].x, cf[k]);
                        auto j = upper_view(views[7], df[2 * q + 1][a].x, cf[k]);
                        mpz_addmul(diff[0].x, u, v);
                        mpz_addmul(diff[0].x, x, h);
                        mpz_addmul(diff[1].x, u, w);
                        mpz_addmul(diff[1].x, x, j);
                        mpz_addmul(diff[2].x, z, v);
                        mpz_addmul(diff[2].x, y, h);
                        mpz_addmul(diff[3].x, z, w);
                        mpz_addmul(diff[3].x, y, j);
                    }
                }
            }
            for (int i = 0; i < 4; i++) mpz_tdiv_q_2exp(f[i][a].x, acc[i].x, rescale);
            if (differentiate)
                for (int i = 0; i < 4; i++) mpz_tdiv_q_2exp(derivatives[m][i][a].x, diff[i].x, rescale);
            // The kernel row enters the two off-diagonal entries.
            for (int i = 0; i < 2; i++) {
                from_bytes(tmp, kernel_row + (i * (p + 1) + a) * stride, stride);
                mpz_add(f[1 + i][a].x, f[1 + i][a].x, tmp.x);
            }
        }
        fbits[m] = row_bits(f);
        if (differentiate) fbits[m] = std::max(fbits[m], row_bits(derivatives[m]));
        max_bits = std::max(max_bits, fbits[m]);
        if (m < r) {
            // Later rows are smaller, so their moments need a shorter kernel.
            int kernel_bits = std::min(bits, fbits[m] + 28 + (64 - __builtin_clzl((unsigned long)p + 1)));
            Poly short_kernel;
            const Poly* kernel = &moments_kernel;
            if (kernel_bits < bits) {
                Mp shorter;
                mpz_tdiv_q_2exp(shorter.x, moment_scale.x, bits - kernel_bits);
                reciprocal(short_kernel, 2 * p + r + 5, 1, shorter);
                kernel = &short_kernel;
            }
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int i = 0; i < 4; i++) {
                moments[m][i] = hankel(f[i], *kernel, p + r + 3, kernel_bits);
                if (differentiate) {
                    V combined(p + 1);
                    for (int a = 0; a <= p; a++) mpz_add(combined[a].x, f[i][a].x, derivatives[m][i][a].x);
                    derivative_moments[m][i] = hankel(combined, *kernel, p + r + 3, kernel_bits);
                }
            }
        }
        if (m < r) {
            mbits[m] = row_bits(moments[m]);
            if (differentiate) mbits[m] = std::max(mbits[m], row_bits(derivative_moments[m]));
        }
        if (m == r) {
            std::vector<Row>().swap(moments);
            std::vector<Row>().swap(derivative_moments);
        }
    }

    // The correction (1/lambda) int_J^oo F(t, x)^T F(t, y) dt applied to a source
    // with moments source[j][a] = sum_y w_y z_j(y) (y/J)^a.  With n = k + a,
    //   agg[i][n]  = sum_k sum_j F_k[i][j][a] source[j][a],
    //   hn[i][n]   = sum_n' agg[i][n'] / (n + n' + 3),
    //   answer[j][a] = response_scale * sum_k sum_i F_k[i][j][a] hn[i][a + k],
    // and the correction at x is sum_a answer[j][a] (x/J)^a.
    void response(const std::array<V, 2>& source, std::array<V, 2>& answer) {
        int total = p + r;
        std::array<V, 2> agg = {V(total + 1), V(total + 1)}, hn;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int index = 0; index <= total; index++) {
            for (int k = std::max(0, index - p); k <= std::min(index, r); k++) {
                int a = index - k;
                auto& f = factors[k];
                for (int side = 0; side < 2; side++)
                    for (int j = 0; j < 2; j++) mpz_addmul(agg[side][index].x, f[2 * side + j][a].x, source[j][a].x);
            }
            for (int j = 0; j < 2; j++) mpz_tdiv_q_2exp(agg[j][index].x, agg[j][index].x, bits);
        }
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int j = 0; j < 2; j++) hn[j] = hankel(agg[j], gram_kernel, total + 1, bits);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int a = 0; a <= p; a++) {
            for (int k = 0; k <= r; k++)
                for (int j = 0; j < 2; j++)
                    for (int side = 0; side < 2; side++)
                        mpz_addmul(answer[j][a].x, factors[k][2 * side + j][a].x, hn[side][a + k].x);
            for (int j = 0; j < 2; j++) {
                mpz_tdiv_q_2exp(answer[j][a].x, answer[j][a].x, bits);
                mpz_mul(answer[j][a].x, answer[j][a].x, response_scale.x);
                mpz_tdiv_q_2exp(answer[j][a].x, answer[j][a].x, bits);
            }
        }
    }

    // sum_{n,n'} ((F + 2D) source)[n] (F source)[n'] / (n + n' + 3): lambda^2 J^3
    // times minus the lambda-derivative of the tail's quadratic form.
    void slope_integral(const unsigned char* in, int stride, unsigned char* output) {
        if (!differentiate) std::abort();
        int count = p + r + 1;
        std::array<V, 2> src = {V(p + 1), V(p + 1)}, agg = {V(count), V(count)}, both = {V(count), V(count)};
        for (int j = 0; j < 2; j++)
            for (int a = 0; a <= p; a++) from_bytes(src[j][a], in + (size_t(j) * (p + 1) + a) * stride, stride);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < count; i++)
            for (int side = 0; side < 2; side++) {
                Mp g;
                for (int k = std::max(0, i - p); k <= std::min(i, r); k++)
                    for (int j = 0; j < 2; j++) {
                        int a = i - k;
                        mpz_addmul(agg[side][i].x, factors[k][2 * side + j][a].x, src[j][a].x);
                        mpz_addmul(g.x, derivatives[k][2 * side + j][a].x, src[j][a].x);
                    }
                mpz_tdiv_q_2exp(agg[side][i].x, agg[side][i].x, bits);
                mpz_tdiv_q_2exp(g.x, g.x, bits);
                mpz_mul_ui(both[side][i].x, g.x, 2);
                mpz_add(both[side][i].x, both[side][i].x, agg[side][i].x);
            }
        Mp value;
        for (int j = 0; j < 2; j++) {
            auto integrals = hankel(agg[j], gram_kernel, count, bits);
            for (int i = 0; i < count; i++) mpz_addmul(value.x, both[j][i].x, integrals[i].x);
        }
        mpz_tdiv_q_2exp(value.x, value.x, bits);
        if (!to_bytes(output, stride, value)) std::abort();
    }

    void response_bytes(const unsigned char* input, int stride, unsigned char* output) {
        std::array<V, 2> source = {V(p + 1), V(p + 1)}, answer = {V(p + 1), V(p + 1)};
        for (int j = 0; j < 2; j++)
            for (int a = 0; a <= p; a++)
                from_bytes(source[j][a], input + (size_t(j) * (p + 1) + a) * stride, stride);
        response(source, answer);
        for (int j = 0; j < 2; j++)
            for (int a = 0; a <= p; a++)
                if (!to_bytes(output + (size_t(j) * (p + 1) + a) * stride, stride, answer[j][a])) std::abort();
    }
};

extern "C" {

// inverse = 2^bits/(lambda J), as one fixed-point integer of `bytes` bytes.
void* tail_create(int degree, int order, int bits, int threads, const unsigned char* inverse, int bytes) {
    Tail* s = new Tail(degree, order, bits, threads);
    Mp v;
    from_bytes(v, inverse, bytes);
    s->prepare(v);
    return s;
}

void tail_enable_derivative(void* ptr) {
    Tail& s = *static_cast<Tail*>(ptr);
    s.differentiate = true;
    s.derivatives.resize(s.r + 1);
    s.derivative_moments.resize(s.r);
}

// scale = 2^bits/(lambda J^3), the factor in front of the response.
void tail_set_response_scale(void* s, const unsigned char* scale, int stride) {
    from_bytes(static_cast<Tail*>(s)->response_scale, scale, stride);
}

// Rows must be appended in the order m = 0, 1, ..., order.
void tail_append_row(void* s, int m, const unsigned char* kernel_row, int bytes) {
    static_cast<Tail*>(s)->append(m, kernel_row, bytes);
}

void tail_response(void* s, const unsigned char* moments, int stride, unsigned char* out) {
    static_cast<Tail*>(s)->response_bytes(moments, stride, out);
}

void tail_slope_integral(void* ptr, const unsigned char* moments, int stride, unsigned char* out) {
    static_cast<Tail*>(ptr)->slope_integral(moments, stride, out);
}

// Moments sum_y v(y) (y/J)^a of a source on n nodes y = mant 2^exps, with
// J = jm 2^je, for the two components stored one after the other.
void tail_moments(int n, int p, int threads, const unsigned long* mant, const int* exps, unsigned long jm, int je,
                  const unsigned char* input, int stride, unsigned char* output) {
    std::array<V, 2> result = {V(p + 1), V(p + 1)};
    #pragma omp parallel num_threads(threads)
    {
        std::array<V, 2> partial = {V(p + 1), V(p + 1)};
        #pragma omp for schedule(dynamic, 16)
        for (int i = 0; i < n; i++)
            for (int side = 0; side < 2; side++) {
                Mp v;
                from_bytes(v, input + (size_t(side) * n + i) * stride, stride);
                int shift = exps[i] - je;
                for (int a = 0; a <= p && mpz_sgn(v.x); a++) {
                    mpz_add(partial[side][a].x, partial[side][a].x, v.x);
                    mpz_mul_ui(v.x, v.x, mant[i]);
                    if (shift > 0) mpz_mul_2exp(v.x, v.x, shift);
                    else mpz_tdiv_q_2exp(v.x, v.x, -shift);
                    mpz_tdiv_q_ui(v.x, v.x, jm);
                }
            }
        #pragma omp critical(merge_moments)
        for (int side = 0; side < 2; side++)
            for (int a = 0; a <= p; a++) mpz_add(result[side][a].x, result[side][a].x, partial[side][a].x);
    }
    for (int j = 0; j < 2; j++)
        for (int a = 0; a <= p; a++)
            if (!to_bytes(output + (size_t(j) * (p + 1) + a) * stride, stride, result[j][a])) std::abort();
}

int tail_export_row(void* ptr, int m, const char* path) {
    Tail& s = *static_cast<Tail*>(ptr);
    FILE* f = std::fopen(path, "wb");
    if (!f) return 1;
    bool ok = true;
    for (const auto& line : s.factors[m])
        for (const auto& v : line)
            if (!mpz_out_raw(f, v.x)) ok = false;
    if (s.differentiate)
        for (const auto& line : s.derivatives[m])
            for (const auto& v : line)
                if (!mpz_out_raw(f, v.x)) ok = false;
    return std::fclose(f) || !ok;
}

int tail_import_row(void* ptr, int m, const char* path) {
    Tail& s = *static_cast<Tail*>(ptr);
    FILE* f = std::fopen(path, "rb");
    if (!f) return 1;
    bool ok = true;
    auto read = [&](Row& row) {
        for (auto& line : row) {
            line.resize(s.p + 1);
            for (auto& v : line)
                if (!mpz_inp_raw(v.x, f)) ok = false;
        }
    };
    read(s.factors[m]);
    if (s.differentiate) read(s.derivatives[m]);
    s.max_bits = std::max(s.max_bits, row_bits(s.factors[m]));
    if (s.differentiate) s.max_bits = std::max(s.max_bits, row_bits(s.derivatives[m]));
    if (std::fgetc(f) != EOF) ok = false;
    return std::fclose(f) || !ok;
}

// Bit length of the largest coefficient appended or imported so far.
int tail_maximum_bits(void* s) { return static_cast<Tail*>(s)->max_bits; }

void tail_free(void* s) { delete static_cast<Tail*>(s); }

}
