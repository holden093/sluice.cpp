#!/bin/sh
[ "$(sh maxof.sh 3 10 9)" = 10 ] || { echo "FAIL: maxof 3 10 9"; exit 1; }
echo ok
