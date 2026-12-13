import csv
import sys

rd = csv.DictReader(open(sys.argv[1]))
if sys.argv[2] not in rd.fieldnames:
    print("no column", file=sys.stderr)
    sys.exit(2)
total = 0.0
for row in rd:
    total += float(row[sys.argv[2]] or 0)
print(round(total, 2))
