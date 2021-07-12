#!/bin/sh
awk '{printf "%*s\t%*s\n", length($2), $1, length($1), $2}' "$1" | sed 's/ /N/g'