#!/bin/sh
# print the largest of the numbers given as arguments
printf '%s\n' "$@" | sort -n | tail -n 1
