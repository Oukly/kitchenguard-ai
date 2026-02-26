#!/bin/sh
set -eu

version="1.28.0"
archive="onnxruntime-osx-arm64-${version}.tgz"
expected_sha256="1268b359718099bde2cedb55787f182a130067bc4f31e8c88478c445b850d3d8"
url="https://github.com/microsoft/onnxruntime/releases/download/v${version}/${archive}"
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
destination="${script_dir}/../.deps/onnxruntime-osx-arm64-${version}"

if [ -f "${destination}/include/onnxruntime_cxx_api.h" ]; then
  echo "ONNX Runtime already prepared at ${destination}"
  exit 0
fi

temporary_dir=$(mktemp -d)
trap 'rm -rf "$temporary_dir"' EXIT INT TERM
curl -fL "$url" -o "${temporary_dir}/${archive}"
measured_sha256=$(shasum -a 256 "${temporary_dir}/${archive}" | awk '{print $1}')
if [ "$measured_sha256" != "$expected_sha256" ]; then
  echo "ONNX Runtime checksum mismatch" >&2
  echo "expected=${expected_sha256}" >&2
  echo "measured=${measured_sha256}" >&2
  exit 1
fi
mkdir -p "${script_dir}/../.deps"
tar -xzf "${temporary_dir}/${archive}" -C "${script_dir}/../.deps"
echo "ONNX Runtime prepared at ${destination}"
