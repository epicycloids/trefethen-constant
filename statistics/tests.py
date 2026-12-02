"""Statistics of the certified digits and partial quotients of the norm.

    python statistics/tests.py

Writes `statistics/results.json` and prints a summary.  The question asked of
every statistic is the same: is its value typical of a number drawn at random?
Where a reference distribution is not classical the answer comes from
simulation, with a fixed seed, so that every figure can be reproduced.
"""
import json
import math
import random
from collections import Counter

from mpmath import gammainc, mp

from enclosure import ROOT, continued_fraction, convergent, digits, endpoints

SEED = 10048
BASES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16)
KHINCHIN = 2.6854520010653064
LEVY = math.pi ** 2 / (12 * math.log(2))
CHI_SQUARE_SAMPLES = 10000    # random numbers for the tail of the chi-square statistic of the quotients


def chi_square_tail(statistic, freedom):
    """P(chi^2 with the given degrees of freedom >= statistic)."""
    mp.dps = 20
    return float(gammainc(freedom / 2, statistic / 2, math.inf, regularized=True))


def frequencies(sequence, base):
    """Digit counts, Pearson's chi-square against the uniform law, and its tail probability."""
    counts = Counter(sequence)
    expected = len(sequence) / base
    statistic = sum((counts[d] - expected) ** 2 / expected for d in range(base))
    return {"count": len(sequence), "counts": [counts[d] for d in range(base)],
            "chi_square": statistic, "p_value": chi_square_tail(statistic, base - 1)}


def longest_run(sequence):
    """Length, value and position (counting from one) of the longest run of equal digits."""
    best, start = (0, None, None), 0
    for i in range(1, len(sequence) + 1):
        if i == len(sequence) or sequence[i] != sequence[start]:
            if i - start > best[0]:
                best = (i - start, sequence[start], start + 1)
            start = i
    return best


def run_lengths(sequence):
    """Number of maximal runs of each length."""
    lengths, start = Counter(), 0
    for i in range(1, len(sequence) + 1):
        if i == len(sequence) or sequence[i] != sequence[start]:
            lengths[i - start] += 1
            start = i
    return dict(sorted(lengths.items()))


def blocks(sequence, length):
    """How many distinct blocks of the given length occur, and where the last new one first appears."""
    first = {}
    for i in range(len(sequence) - length + 1):
        first.setdefault(tuple(sequence[i:i + length]), i + 1)
    return len(first), max(first.values())


def longest_repeat(sequence):
    """The longest block that occurs twice, with the positions of two occurrences."""
    text = "".join(map(str, sequence))
    length, found = 1, None
    while True:
        seen, repeat = {}, None
        for i in range(len(text) - length + 1):
            block = text[i:i + length]
            if block in seen:
                repeat = (block, seen[block] + 1, i + 1)
                break
            seen[block] = i
        if repeat is None:
            return found
        found, length = repeat, length + 1


def longest_palindrome(sequence):
    """The longest palindromic block and its position."""
    best = (0, 0)
    for center in range(len(sequence)):
        for left, right in ((center, center), (center, center + 1)):
            while left >= 0 and right < len(sequence) and sequence[left] == sequence[right]:
                left, right = left - 1, right + 1
            if right - left - 1 > best[0]:
                best = (right - left - 1, left + 2)
    length, start = best
    return "".join(map(str, sequence[start - 1:start - 1 + length])), start


_TAIL = {}


def binomial_tail(trials, successes, chance):
    """-log10 P(Binomial(trials, chance) >= successes), cached."""
    key = (trials, successes, chance)
    if key not in _TAIL:
        tail = sum(math.comb(trials, k) * chance ** k * (1 - chance) ** (trials - k)
                   for k in range(successes, trials + 1))
        _TAIL[key] = -math.log10(tail)
    return _TAIL[key]


def densest_window(sequence, base=10, shortest=5, longest=60):
    """The most surprising concentration of one digit in one window.

    For every digit and every window of between `shortest` and `longest`
    consecutive places, score the count of that digit by the binomial tail
    probability of a count at least as large.  Returns the best score as
    -log10 of that probability, with the digit, window length, count and position.
    """
    n, best = len(sequence), (0.0,)
    prefix = [[0] * (n + 1) for _ in range(base)]
    for i, digit in enumerate(sequence):
        for d in range(base):
            prefix[d][i + 1] = prefix[d][i] + (digit == d)
    for width in range(shortest, longest + 1):
        for d in range(base):
            sums = prefix[d]
            count = max(sums[i + width] - sums[i] for i in range(n - width + 1))
            score = binomial_tail(width, count, 1 / base)
            if score > best[0]:
                start = next(i for i in range(n - width + 1) if sums[i + width] - sums[i] == count)
                best = (score, d, width, count, start + 1)
    return best


def opening_score(sequence, base=10, shortest=5, longest=60):
    """The score of `densest_window` restricted to windows that start at the first place."""
    counts, best = [0] * base, 0.0
    for i, digit in enumerate(sequence[:longest]):
        counts[digit] += 1
        if i + 1 >= shortest:
            best = max(best, max(binomial_tail(i + 1, c, 1 / base) for c in counts if c))
    return best


def quotient_statistics(quotients):
    """Summary statistics of partial quotients a1, a2, ... (the integer part excluded)."""
    n = len(quotients)
    counts = Counter(quotients)
    cells = [counts[k] for k in range(1, 11)] + [n - sum(counts[k] for k in range(1, 11))]
    law = [math.log2(1 + 1 / (k * (k + 2))) for k in range(1, 11)]
    law.append(1 - sum(law))
    statistic = sum((c - n * p) ** 2 / (n * p) for c, p in zip(cells, law))
    log_denominator = math.log(convergent([0] + list(quotients)).denominator)
    return {"count": n, "cells": cells, "gauss_kuzmin": [n * p for p in law],
            "chi_square": statistic, "p_value": chi_square_tail(statistic, 10),
            "geometric_mean": math.exp(sum(map(math.log, quotients)) / n),
            "levy": log_denominator / n, "largest": sorted(quotients, reverse=True)[:5]}


def random_quotients(rng, scale, count):
    """The first `count` partial quotients (after a0) of a random real number."""
    numerator, denominator, out = rng.randrange(scale), scale, []
    while len(out) <= count:
        quotient, remainder = divmod(numerator, denominator)
        out.append(quotient)
        numerator, denominator = denominator, remainder
    return out[1:]


def rank(value, sample):
    """Fraction of the simulated values that are at least as large as the observed one."""
    return sum(x >= value for x in sample) / len(sample)


def main():
    rng = random.Random(SEED)
    results = {"seed": SEED}

    # Digit frequencies in every base.
    results["bases"] = {}
    for base in BASES:
        sequence = digits(base)
        entry = frequencies(sequence, base)
        length, digit, position = longest_run(sequence)
        entry["longest_run"] = [length, digit, position]
        # Runs of at least this length occur about N (b - 1) b^-length times in N random digits.
        entry["longest_run_probability"] = 1 - math.exp(-len(sequence) * (base - 1) * base ** -length)
        results["bases"][base] = entry

    # Decimal digits in more detail.
    decimal = digits(10)
    n = len(decimal)
    text = "".join(map(str, decimal))
    detail = {"digit_sum": sum(decimal), "digit_sum_mean": 4.5 * n, "digit_sum_sd": math.sqrt(8.25 * n),
              "run_lengths": run_lengths(decimal), "longest_repeat": longest_repeat(decimal),
              "longest_palindrome": longest_palindrome(decimal)}
    for length in (2, 3, 4):
        distinct, last = blocks(decimal, length)
        expected = 10 ** length * (1 - math.exp(-(n - length + 1) / 10 ** length))
        detail[f"blocks_{length}"] = {"distinct": distinct, "expected": expected, "last_new_at": last}
    detail["first_occurrence"] = {s: text.find(s) + 1 for s in ("1234", "0000", "2002", "1274", "2718", "3141")}
    detail["self_locating"] = [k for k in range(1, n) if text.startswith(str(k), k - 1)]
    detail["self_locating_expected"] = sum(10.0 ** -len(str(k)) for k in range(1, n))
    # Typical place by which all blocks of a given length have occurred (coupon collector).
    detail["all_pairs_typical"] = 100 * (math.log(100) + 0.5772)
    detail["all_triples_typical"] = 1000 * (math.log(1000) + 0.5772)
    # The opening: nine 2s in the first 21 places.  Alone, as a window fixed in
    # advance; and as the best window of any length that starts at the first place.
    opening = opening_score(decimal)
    simulated = [opening_score([rng.randrange(10) for _ in range(60)]) for _ in range(20000)]
    detail["opening"] = {"places": 21, "twos": decimal[:21].count(2),
                         "p_value": 10 ** -binomial_tail(21, decimal[:21].count(2), 0.1),
                         "fraction_of_random_openings_at_least_as_extreme": rank(opening, simulated)}

    # The densest window, calibrated against random digit strings.
    observed = densest_window(decimal)
    simulated = [densest_window([rng.randrange(10) for _ in range(n)])[0] for _ in range(500)]
    detail["densest_window"] = {"score": observed[0], "digit": observed[1], "width": observed[2],
                                "count": observed[3], "position": observed[4],
                                "fraction_of_random_strings_at_least_as_extreme": rank(observed[0], simulated)}
    results["decimal"] = detail

    # The longest run of binary digits, calibrated the same way.
    binary = digits(2)
    run = longest_run(binary)
    simulated = [longest_run([rng.getrandbits(1) for _ in range(len(binary))])[0] for _ in range(2000)]
    results["binary_run"] = {"length": run[0], "digit": run[1], "position": run[2],
                             "fraction_of_random_strings_at_least_as_long": rank(run[0], simulated)}

    # Continued fraction.
    quotients = continued_fraction()
    observed = quotient_statistics(quotients[1:])
    scale = endpoints()[2]
    simulated = [quotient_statistics(random_quotients(rng, scale, len(quotients) - 1)) for _ in range(500)]
    for key in ("geometric_mean", "levy"):
        values = sorted(s[key] for s in simulated)
        observed[key + "_simulated_5_50_95_percent"] = [values[25], values[250], values[475]]
    largest = [s["largest"][0] for s in simulated]
    observed["largest_simulated_median"] = sorted(largest)[250]
    observed["fraction_of_random_numbers_with_larger_maximum"] = rank(observed["largest"][0], largest)
    position = quotients.index(observed["largest"][0])
    # Chance that one of the first `position` quotients is at least this large.
    observed["largest_this_early_probability"] = position * math.log2(1 + 1 / observed["largest"][0])
    before = convergent(quotients[:position])
    observed["largest_at_index"] = position
    observed["convergent_before_largest"] = [str(before.numerator), str(before.denominator)]
    observed["last_denominator_digits"] = len(str(convergent(quotients).denominator))
    # Successive partial quotients are dependent, so the chi-square law with ten degrees of
    # freedom is only a guide for the statistic above.  Its tail probability is estimated from
    # random numbers, the 500 above and more drawn here, after every other figure.
    statistics = [s["chi_square"] for s in simulated]
    statistics += [quotient_statistics(random_quotients(rng, scale, len(quotients) - 1))["chi_square"]
                   for _ in range(CHI_SQUARE_SAMPLES - len(simulated))]
    observed["chi_square_simulated_numbers"] = len(statistics)
    observed["fraction_of_random_numbers_with_larger_chi_square"] = rank(observed["chi_square"], statistics)
    results["continued_fraction"] = observed

    (ROOT / "statistics" / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"decimal places: {n}; chi-square {results['bases'][10]['chi_square']:.2f}, "
          f"p = {results['bases'][10]['p_value']:.2f}")
    for base in BASES:
        entry = results["bases"][base]
        print(f"  base {base:2d}: {entry['count']:6d} digits, chi-square {entry['chi_square']:6.2f}, "
              f"p = {entry['p_value']:.2f}, longest run {entry['longest_run'][0]} "
              f"(probability {entry['longest_run_probability']:.3f})")
    window = detail["densest_window"]
    print(f"densest window: {window['count']} copies of {window['digit']} in {window['width']} places at "
          f"{window['position']}; {window['fraction_of_random_strings_at_least_as_extreme']:.0%} of random strings do as well")
    print(f"binary: run of {run[0]} at bit {run[2]}; "
          f"{results['binary_run']['fraction_of_random_strings_at_least_as_long']:.1%} of random strings do as well")
    print(f"continued fraction: {observed['count']} quotients, chi-square {observed['chi_square']:.2f} "
          f"(chi-square law {observed['p_value']:.2f}, simulated "
          f"{observed['fraction_of_random_numbers_with_larger_chi_square']:.3f}), geometric mean {observed['geometric_mean']:.4f} "
          f"(Khinchin {KHINCHIN:.4f}), Levy {observed['levy']:.4f} ({LEVY:.4f}), largest {observed['largest'][0]}")


if __name__ == "__main__":
    main()
