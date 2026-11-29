"""A quick self-test: certify a little over a hundred places and compare.

Runs one small stage from a sixty-place seed in a temporary directory and
checks the certified digits against the leading digits of the norm.
"""
import argparse
import sys
import tempfile

from plan import Files, Stage
import stage as driver

# The norm to 150 decimal places.
KNOWN = ("1.27422415282122818821234063972507809947246945663850"
         "39177038103174979396767267660606818952168758558777"
         "49801104433713321407813371070348732036896846771835")


def main():
    parser = argparse.ArgumentParser(description="Certify about a hundred places and compare.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        Stage.with_default_sizes(100, KNOWN[:62]).save(root)
        places = driver.run(root, args.threads)
        digits = Files(root).digits.read_text().strip()
    if places < 100:
        sys.exit(f"only {places} places were certified")
    if digits != KNOWN[:len(digits)]:
        sys.exit("the certified digits differ from the known ones")
    print("passed:", places, "certified places agree with the known digits")


if __name__ == "__main__":
    main()
