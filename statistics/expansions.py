"""Write the certified binary and hexadecimal digits and the continued fraction.

    python statistics/expansions.py

Each output file in `digits/` contains only what the enclosure certifies.
"""
from enclosure import ROOT, continued_fraction, digits


def main():
    out = ROOT / "digits"
    binary = digits(2)
    (out / "binary.txt").write_text("1." + "".join(map(str, binary)) + "\n")
    hexadecimal = digits(16)
    (out / "hexadecimal.txt").write_text("1." + "".join("0123456789abcdef"[d] for d in hexadecimal) + "\n")
    quotients = continued_fraction()
    (out / "continued-fraction.txt").write_text(" ".join(map(str, quotients)) + "\n")
    print(f"{len(binary)} binary digits, {len(hexadecimal)} hexadecimal digits, "
          f"{len(quotients) - 1} partial quotients after the integer part")


if __name__ == "__main__":
    main()
