#!/bin/sh
# print the largest of the numbers given as arguments
printf '%s\n' "$@" | sort | tail -n 1
