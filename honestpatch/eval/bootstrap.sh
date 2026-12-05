#!/usr/bin/env bash
# Pinned-toolchain bootstrap for the judge's rerun (the Halo image has curl but no Rust/Node).
# STATUS: draft, pending the Discord answer — see honestpatch/README.md "Open questions".
# Downloads pinned toolchains into a temp dir at run time; installs nothing system-wide.

set -euo pipefail

RUST_VERSION="1.85.0"   # TODO: pin the exact toolchain verified by tasks/verify_tasks.py
NODE_VERSION="v22.14.0" # TODO: pin the exact runtime verified locally

fetch_rust() {
  local dest="${1:?}"
  local base="https://static.rust-lang.org/dist/${RUST_VERSION}"
  local triple="x86_64-unknown-linux-gnu"
  # Minimal profile keeps the tarball small; rustc + cargo only.
  curl -fsSL "${base}/rust-${RUST_VERSION}-${triple}.tar.xz" | tar -xJ -C "$dest"
  curl -fsSL "${base}/rust-std-${RUST_VERSION}-${triple}.tar.xz" | tar -xJ -C "$dest"
  curl -fsSL "${base}/cargo-${RUST_VERSION}-${triple}.tar.xz" | tar -xJ -C "$dest"
  export PATH="${dest}/rust-${RUST_VERSION}-${triple}/bin:${PATH}"
  rustc --version
}

fetch_node() {
  local dest="${1:?}"
  curl -fsSL "https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-linux-x64.tar.xz" \
    | tar -xJ -C "$dest"
  export PATH="${dest}/node-${NODE_VERSION}-linux-x64/bin:${PATH}"
  node --version
}

"${1:?usage: bootstrap.sh rust|node <temp-dir>}" "${2:?temp-dir}"
