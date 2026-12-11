import csv
import sys
from decimal import Decimal


def main(argv):
    if len(argv) != 3:
        print("usage: csvsum.py FILE COLUMN", file=sys.stderr)
        return 2
    with open(argv[1], newline="") as f:
        reader = csv.DictReader(f)
        if argv[2] not in (reader.fieldnames or []):
            print("no column " + argv[2], file=sys.stderr)
            return 2
        total = Decimal(0)
        for row in reader:
            cell = (row.get(argv[2]) or "").strip()
            if cell:
                total += Decimal(cell)
    print(int(total) if total == total.to_integral() else total.quantize(Decimal("0.01")))
    return 0


sys.exit(main(sys.argv))
