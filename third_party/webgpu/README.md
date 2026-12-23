# WebGPU C headers

`webgpu.h` (BSD-3-Clause, the webgpu-headers project) and `wgpu.h` (MIT or Apache-2.0, the
wgpu-native project), copied unchanged from the package that ships wgpu-native 29.0.1.1. The C
interface changes between major versions, so headers and library must come from the same release;
`native/pgpu_webgpu.c` refuses a library with another major version.

To move to a newer release: replace both headers, update `WGPU_MAJOR` in `native/pgpu_webgpu.c` and
the table in `tools/fetch_wgpu.py`, and run `make test` on a machine with a driver.
