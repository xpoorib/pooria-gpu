# Benchmarks

`make bench` compares every device of a machine with the CPU reference backend and prints a table like the one below. The CPU side is plain C on one thread, not a tuned matrix library; it is what a program gets without a GPU.

A GitHub Actions macOS runner, whose virtual GPU hands the work to an Apple silicon GPU, on 23 December 2026. Milliseconds, with the speed-up over the CPU in brackets:

| | CPU reference | Metal, virtual GPU |
| --- | ---: | ---: |
| compute: a*x + y, 4M numbers | 2.38 | 14.36 (0.2x) |
| compute: sin, 4M numbers | 17.88 | 13.2 (1.4x) |
| compute: sum, 4M numbers | 4.65 | 5.41 (0.9x) |
| compute: sum, 1024 numbers | 0.0 | 5.7 (0.0x) |
| compute: matrix product, 128 x 128 | 0.16 | 5.39 (0.0x) |
| compute: matrix product, 512 x 512 | 10.42 | 15.46 (0.7x) |
| compute: matrix product, 1024 x 1024 | 101.59 | 35.68 (2.8x) |
| compute: 11 x 11 Gaussian blur, 1920 x 1080 | 392.43 | 17.45 (22.5x) |
| compute: Sobel edges, 1920 x 1080 | 19.42 | 10.52 (1.8x) |
| with transfer: a*x + y, 1M numbers | 10.78 | 36.28 (0.3x) |
| with transfer: 11 x 11 blur, 1920 x 1080 | 480.64 | 41.59 (11.6x) |

What to take from it:

- **Every wait cost about 5 ms here**, however small the work. A virtual GPU has more of this than a card in the machine, but no GPU is free of it. Chain operations and read once at the end.
- **Much arithmetic per number pays off**: large matrix products and wide filters. One addition per number does not, because the CPU is done by the time the data has moved.
- **Turning POORIA lists into buffers and back takes time too**, which the "with transfer" rows include. Keep data on the device between steps.

This is one run on shared hardware, so expect other numbers elsewhere. There are no results from a graphics card used directly yet; [HARDWARE.md](HARDWARE.md#report-a-result) says how to contribute one. Software drivers such as lavapipe are slower than the CPU reference and are only good for testing.
