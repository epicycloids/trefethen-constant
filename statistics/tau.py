"""The sum of the ten answers of the 100-Digit Challenge, to 10,000 decimal places.

    python statistics/tau.py

Trefethen called the sum of the ten answers tau = 1.497258836... and wondered
whether its ten thousandth digit would ever be computed.  Bornemann, Laurie,
Wagon and Waldvogel published nine of the answers to 10,002 significant digits;
the answer to Problem 3 was the one missing.  This program downloads the nine
published values, checks them against recorded SHA-256 digests, adds the
enclosure of the norm from `digits/enclosure.json`, and writes the decimal
places of tau that the sum determines to `statistics/tau.txt`.

Each published value is taken to be correct to within one unit of its last
printed digit, whether it was rounded or truncated.  The nine values are not
certified here; the statement about tau is conditional on them.
"""
import hashlib
import urllib.request
from pathlib import Path

from enclosure import ROOT, endpoints

SITE = "https://www-m3.ma.tum.de/bornemann/challengebook/"
PUBLISHED = {  # problem: (path on the book's site, SHA-256 of the file)
    1: ("Chapter1/sol1_10002.txt", "c472942f5d3d225bf508ba0a191f592a0f99a06abee61013dd6fda434ab7a8e4"),
    2: ("Chapter2/sol2_10002.txt", "4c030912fad10f5348481052a7c84146ca3a1a6c070c2e0e223620c597830fde"),
    4: ("Chapter4/sol4_10002.txt", "c068b60400f22ea47feb5423dc6ff2a1a87d2e98b1aeb69eea5188260c76d53d"),
    5: ("Chapter5/sol5_10002.txt", "370c3a3244b70b512d47e034c86278b63c36ddb4fe24d4ea95d39a5c1b65668d"),
    6: ("Chapter6/sol6_10002.txt", "f81fe27eb2ad551cc733a2dd38317be89bc36a2509f0bdc7bfc434305add2152"),
    7: ("Chapter7/sol7_10002.txt", "b4753a3ce5cdca23491df490a61a8c478a3140b11f3e4cfd0268edf9c1a04fc1"),
    8: ("Chapter8/sol8_10002.txt", "d07d778c771c18f89d922517317ee09f4c1f17af73e7d503cbbcd69cd27030e7"),
    9: ("Chapter9/sol9_10002.txt", "a763b1b40e3879422bda745fc6215a6dc9596ca50a12c9f78bc799ce4d9bbfec"),
    10: ("Chapter10/s10_10002.txt", "e1562be410b2eb6a7c36e0f5f8f81095c3184112462fb3a2a951e53af67e413f"),
}
CACHE = ROOT / "statistics" / "published"


def published_value(problem):
    """A published answer as (numerator, number of decimal places): value = numerator / 10^places."""
    path, digest = PUBLISHED[problem]
    cached = CACHE / Path(path).name
    if not cached.exists():
        CACHE.mkdir(exist_ok=True)
        with urllib.request.urlopen(SITE + path, timeout=60) as response:
            cached.write_bytes(response.read())
    data = cached.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"the published value of Problem {problem} has changed")
    text = "".join(data.decode().replace("\\", "").split())  # lines are continued with backslashes
    sign = -1 if text.startswith("-") else 1
    whole, fraction = text.lstrip("-").split(".")
    return sign * int(whole + fraction), len(fraction)


def main():
    lower, upper, scale = endpoints()
    places = len(str(scale)) - 1
    low, high = lower, upper
    for problem in PUBLISHED:
        numerator, digits = published_value(problem)
        unit = 10 ** (places - digits)
        low += (numerator - 1) * unit
        high += (numerator + 1) * unit

    def decimal(value):
        text = str(value).zfill(places + 1)
        return text[:-places] + "." + text[-places:]

    a, b = decimal(low), decimal(high)
    agree = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    determined = agree - 2  # decimal places on which both ends of the sum agree
    (ROOT / "statistics" / "tau.txt").write_text(a[:agree] + "\n")
    print(f"tau = {a[:32]}...")
    print(f"{determined} decimal places are determined; places {determined - 9} to {determined}: {a[agree - 10:agree]}")
    if determined >= 10000:
        print(f"the 10,000th decimal place is {a[2 + 9999]}; the 10,000th significant digit is {a[2 + 9998]}")


if __name__ == "__main__":
    main()
