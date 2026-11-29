#!/bin/bash
# Installs the packages needed to build PoCo-Tree and fetch its datasets (Debian/Ubuntu).
#   build:            g++ (C++17) + make (build-essential), cmake >= 3.16
#   scripts/download.sh: wget, zstd, md5sum (coreutils)
set -e

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

$SUDO apt-get update
$SUDO apt-get install -y build-essential cmake wget zstd coreutils
