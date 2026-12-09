#!/bin/sh
set -eu
exec python3 -S "$(dirname "$0")/compiler.py" "$@"
