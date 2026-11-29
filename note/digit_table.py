"""Typeset the decimal places for the appendix of the note.

    python note/digit_table.py

Reads `digits/decimal.txt` and writes `note/generated/digit-table.tex`: one
hundred places to a line, in groups of ten, each line led by the position of
its first digit.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    places = (ROOT / "digits" / "decimal.txt").read_text().strip().partition(".")[2]
    lines = []
    for start in range(0, len(places), 100):
        row = places[start:start + 100]
        groups = " ".join(row[i:i + 10] for i in range(0, len(row), 10))
        lines.append(f"\\noindent\\makebox[2.4em][r]{{{start + 1}}}\\quad {groups}\\par")
    out = ROOT / "note" / "generated"
    out.mkdir(exist_ok=True)
    (out / "digit-table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
