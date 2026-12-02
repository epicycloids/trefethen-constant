"""Typeset the decimal places for appendix D of the note.

    python note/digit_table.py

Reads `digits/decimal.txt` and writes `note/generated/digit-table.tex`: the
decimal places of the norm, fifty to a line in groups of five, each line
preceded by the position of its first digit.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
PER_LINE, GROUP = 50, 5


def main():
    text = (HERE.parent / "digits" / "decimal.txt").read_text().strip()
    whole, places = text.split(".")
    assert whole == "1" and places.isdigit()
    lines = []
    for start in range(0, len(places), PER_LINE):
        chunk = places[start:start + PER_LINE]
        groups = " ".join(chunk[i:i + GROUP]
                          for i in range(0, len(chunk), GROUP))
        lines.append(r"\noindent\makebox[3em][r]{%d}\quad %s\par"
                     % (start + 1, groups))
    (HERE / "generated").mkdir(exist_ok=True)
    target = HERE / "generated" / "digit-table.tex"
    target.write_text("\n".join(lines) + "\n")
    print(f"{len(places)} places in {len(lines)} lines")


if __name__ == "__main__":
    main()
