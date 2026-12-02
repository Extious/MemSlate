#!/bin/sh
set -eu

DATA_DIR="${MEMSLATE_DATA_DIR:-/data}"
mkdir -p "${DATA_DIR}/models"

if [ "$(id -u)" = "0" ]; then
    chown -R memslate:memslate "${DATA_DIR}"
    exec gosu memslate "$@"
fi

exec "$@"
