#!/bin/sh
# build dist/out.txt from data.txt
set -e
mkdir -p dist
{ printf 'LINES=%s\n' "$(wc -l < data.txt | tr -d ' ')"; tr a-z A-Z < data.txt; } > dist/out.txt
echo "built by build.sh" > dist/.stamp
# edited
