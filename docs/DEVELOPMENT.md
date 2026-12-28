# Development

## Layout

| | |
| --- | --- |
| `native/pgpu.h` | the C interface; knows nothing about POORIA |
| `native/pgpu_core.c`, `pgpu_ops.c` | devices, buffers, checks, and splitting operations into dispatches |
| `native/pgpu_webgpu.c` | the WebGPU backend |
| `native/pgpu_cpu.c` | the CPU backend: the fallback, and what the tests compare with |
| `native/pgpu_native.c` | the native functions behind the POORIA modules |
| `kernels/*.wgsl` | the built-in operations; `tools/embed_kernels.py` turns them into `native/pgpu_kernels.h` |
| `src/*.pooria` | the POORIA modules |
| `integrations/` | what is needed only together with another POORIA project |

`tools/build.sh` clones pooria-language at a fixed revision, adds our natives and modules, and builds it. Nothing in the other projects is changed.

## Rules that are easy to break

- **Every operation exists twice**, in `kernels/` and in `pgpu_cpu.c`, with the same parameters. Change both, then add it to `tests/c/test_core.c`.
- **Check before submitting.** wgpu-native ends the process on an invalid command buffer. The core therefore checks sizes, aliasing and limits first, and never destroys a buffer the GPU may still use.
- **Root before allocating.** A native that builds a list has to push it with `vm_push` while it allocates the next value.

## Tests

| | |
| --- | --- |
| `make test-c DEVICE=software` | C: every operation, device against CPU reference |
| `make test-asan` | the same under AddressSanitizer and UBSan |
| `make test-por` | the POORIA modules on every device found |
| `make integrations` | against the other projects' own functions |

`DEVICE` is a choice of `GPU.open_as()`. Without a GPU, a software driver runs the GPU path: `mesa-vulkan-drivers` on Linux; Windows has one built in. `POORIA_GPU_REQUIRE=1` makes a missing device an error, which CI uses.

CI runs these on Linux, Windows and macOS, except that Windows has no sanitizers and the integrations are tested on Linux only. It puts the tested devices on the summary page. `tools/ci_results.sh` prints that page.

## Releasing

1. Set the version in `pooria.json` and in `native/pgpu.h`, and rewrite `docs/RELEASE_NOTES.md`.
2. Push a tag: `git tag v0.1.0 && git push origin v0.1.0`.

`.github/workflows/release.yml` builds, tests and tries out a package for each system, then publishes them with checksums. `tools/package.sh` makes one locally. GitHub sometimes has no macOS machine free and gives the job up; choose "Re-run failed jobs" on its page, and the release goes on from there.

The POORIA registry is not used: its packages contain only POORIA source, and these modules need natives.

## Upgrading the WebGPU library

See `third_party/webgpu/README.md`.
