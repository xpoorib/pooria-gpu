#ifndef PGPU_H
#define PGPU_H
/* POORIA GPU core: compute devices, buffers, kernels and built-in operations.
 *
 * This header knows nothing about the POORIA VM (see pgpu_native.c for the
 * binding), so the core can be tested in plain C and linked by other native
 * frameworks.
 *
 * Two backends sit behind one interface:
 *   - "cpu":    the reference implementation. Always present, single-threaded.
 *   - "webgpu": wgpu-native, loaded at run time. It drives Vulkan, Metal or
 *               Direct3D 12, whichever the installed graphics driver offers.
 *
 * Every built-in operation is written twice, once in WGSL and once in C, with
 * the same parameters and the same buffer order. That makes the CPU backend
 * both the fallback and the oracle the tests compare the GPU with.
 *
 * Functions that can fail return false or NULL and leave a kind and a message
 * in pgpu_error_kind() / pgpu_error_text(). Not thread-safe: the POORIA VM has
 * one thread, and so has this library. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef PGPU_VERSION
#define PGPU_VERSION "0.1.0"
#endif

/* ---- errors ----------------------------------------------------------- */
/* Kinds: "gpu.device" (no such device, driver trouble), "gpu.memory",
 * "gpu.kernel" (WGSL or binding errors), "gpu.lost" (the device went away),
 * "gpu.unsupported", "gpu.value" (bad argument). */
bool pgpu_fail(const char *kind, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));
const char *pgpu_error_kind(void);
const char *pgpu_error_text(void);

/* ---- devices ---------------------------------------------------------- */
typedef enum { PGPU_KIND_DISCRETE, PGPU_KIND_INTEGRATED, PGPU_KIND_VIRTUAL,
               PGPU_KIND_UNKNOWN, PGPU_KIND_CPU, PGPU_KIND_SOFTWARE } pgpu_kind;

typedef struct {
  char name[160], vendor[96], driver[160];
  char api[12];             /* vulkan, metal, d3d12, d3d11, gl or cpu */
  pgpu_kind kind;
  uint32_t vendor_id, device_id;
  uint64_t max_buffer_bytes;    /* largest buffer a kernel can bind */
  uint32_t max_kernel_buffers;  /* storage buffers in one kernel */
  uint32_t max_workgroups;      /* per dimension of one dispatch */
  uint32_t max_workgroup_size;  /* invocations in one workgroup */
  uint32_t workgroup_memory;    /* bytes */
  bool timestamps;              /* GPU-side timing for the profiler */
  bool float16, subgroups;      /* reported, not used by the built-ins */
} pgpu_info;

const char *pgpu_kind_name(pgpu_kind kind);
/* How well this API and device kind has been tested; see docs/HARDWARE.md. */
const char *pgpu_evidence(const pgpu_info *info);
/* true for discrete, integrated and virtual GPUs; false for the CPU backend
 * and for software drivers such as llvmpipe, SwiftShader and WARP */
bool pgpu_is_hardware(const pgpu_info *info);

/* Finds the devices. The last one is always the CPU backend. The result
 * belongs to the library and stays valid until the next call. */
int pgpu_devices(const pgpu_info **list);
/* Why the WebGPU backend is not available, or "" when it is. */
const char *pgpu_webgpu_problem(void);
/* Version and path of the loaded wgpu-native, or "". */
const char *pgpu_webgpu_library(void);

typedef struct pgpu_device pgpu_device;
/* choice: "auto"        best GPU, else the CPU backend
 *         "gpu"         best GPU, or an error
 *         "discrete", "integrated"   that kind of GPU, or an error
 *         "software"    a software driver (for tests), or an error
 *         "cpu"         the CPU backend
 * POORIA_GPU_DEVICE overrides "auto". */
int pgpu_choose(const char *choice);         /* an index, or -1 */
pgpu_device *pgpu_open(int index);
void pgpu_close(pgpu_device *d);             /* frees everything it owns */
const pgpu_info *pgpu_device_info(const pgpu_device *d);
bool pgpu_is_cpu(const pgpu_device *d);
bool pgpu_flush(pgpu_device *d);             /* submits recorded work */
bool pgpu_finish(pgpu_device *d);            /* submits and waits */

typedef struct {
  uint64_t bytes, peak_bytes;   /* in live buffers */
  uint64_t uploaded, downloaded;
  int64_t buffers, kernels, dispatches, submits;
} pgpu_stats;
const pgpu_stats *pgpu_device_stats(const pgpu_device *d);

/* ---- buffers: arrays of 32-bit elements in device memory -------------- */
typedef enum { PGPU_F32, PGPU_I32, PGPU_U32 } pgpu_dtype;
const char *pgpu_dtype_name(pgpu_dtype t);

typedef struct pgpu_buffer pgpu_buffer;
pgpu_buffer *pgpu_buffer_new(pgpu_device *d, pgpu_dtype t, uint64_t length); /* zeroed */
void pgpu_buffer_free(pgpu_buffer *b);       /* safe while work is in flight */
pgpu_device *pgpu_buffer_device(const pgpu_buffer *b);
pgpu_dtype pgpu_buffer_dtype(const pgpu_buffer *b);
uint64_t pgpu_buffer_length(const pgpu_buffer *b);
bool pgpu_write(pgpu_buffer *b, uint64_t first, const void *data, uint64_t count);
bool pgpu_copy(pgpu_buffer *to, uint64_t to_first, pgpu_buffer *from,
               uint64_t from_first, uint64_t count);
bool pgpu_read(pgpu_buffer *b, uint64_t first, void *data, uint64_t count); /* waits */

/* Reading without waiting. The copy is ordered after all work recorded so far;
 * later writes to the buffer do not change it. */
typedef struct pgpu_readback pgpu_readback;
pgpu_readback *pgpu_read_start(pgpu_buffer *b, uint64_t first, uint64_t count);
bool pgpu_read_ready(pgpu_readback *r);
uint64_t pgpu_read_count(const pgpu_readback *r);
pgpu_dtype pgpu_read_dtype(const pgpu_readback *r);
bool pgpu_read_finish(pgpu_readback *r, void *data);  /* waits */
void pgpu_read_free(pgpu_readback *r);

/* ---- synchronisation -------------------------------------------------- */
typedef struct pgpu_fence pgpu_fence;
pgpu_fence *pgpu_fence_new(pgpu_device *d);  /* covers all work recorded so far */
bool pgpu_fence_done(pgpu_fence *f);
bool pgpu_fence_wait(pgpu_fence *f);
void pgpu_fence_free(pgpu_fence *f);

/* ---- user kernels (WGSL compute shaders) ------------------------------ */
#define PGPU_MAX_BINDINGS 16
#define PGPU_MAX_PARAMS 64
typedef struct pgpu_kernel pgpu_kernel;
/* The shader uses @group(0): storage buffers at bindings 0..n-1 and, if it
 * takes parameters, one uniform buffer at binding n. "gpu.unsupported" on the
 * CPU backend, which cannot run WGSL. */
pgpu_kernel *pgpu_kernel_new(pgpu_device *d, const char *name, const char *wgsl,
                             const char *entry);
void pgpu_kernel_free(pgpu_kernel *k);
bool pgpu_kernel_run(pgpu_kernel *k, pgpu_buffer *const *buffers, int nbuffers,
                     const uint32_t *params, int nparams, const uint32_t groups[3]);

/* ---- built-in operations ---------------------------------------------- */
/* Element-wise. Every result is a new f32 buffer of the same length. */
typedef enum { PGPU_ADD, PGPU_SUB, PGPU_MUL, PGPU_DIV, PGPU_MIN, PGPU_MAX,
               PGPU_POW, PGPU_BINARY_COUNT } pgpu_binary_op;
typedef enum { PGPU_NEG, PGPU_ABS, PGPU_SQRT, PGPU_EXP, PGPU_LOG, PGPU_SIN,
               PGPU_COS, PGPU_TANH, PGPU_SIGMOID, PGPU_RELU, PGPU_FLOOR,
               PGPU_SQUARE,
               PGPU_SCALE,   /* x * a + b */
               PGPU_CLAMP,   /* min(max(x, a), b) */
               PGPU_UNARY_COUNT } pgpu_unary_op;
const char *pgpu_binary_name(int op);
const char *pgpu_unary_name(int op);
pgpu_buffer *pgpu_binary(pgpu_binary_op op, pgpu_buffer *x, pgpu_buffer *y);
pgpu_buffer *pgpu_unary(pgpu_unary_op op, pgpu_buffer *x, float a, float b);
pgpu_buffer *pgpu_axpy(float a, pgpu_buffer *x, pgpu_buffer *y);  /* a * x + y */
pgpu_buffer *pgpu_range(pgpu_device *d, uint64_t n, float start, float step);
/* Uniform in [0, 1). The same seed gives the same bits on every device. */
pgpu_buffer *pgpu_random(pgpu_device *d, uint64_t n, uint32_t seed);

/* Reductions to a one-element buffer, without waiting. */
typedef enum { PGPU_SUM, PGPU_PRODUCT, PGPU_LEAST, PGPU_GREATEST, PGPU_DOT,
               PGPU_REDUCE_COUNT } pgpu_reduce_op;
const char *pgpu_reduce_name(int op);
pgpu_buffer *pgpu_reduce(pgpu_reduce_op op, pgpu_buffer *x, pgpu_buffer *y /* dot */);
/* Two u32: the index of the first smallest or largest element, and the bits
 * of its value. */
pgpu_buffer *pgpu_arg(bool largest, pgpu_buffer *x);

/* Row-major matrices. */
pgpu_buffer *pgpu_matmul(pgpu_buffer *a, pgpu_buffer *b, uint32_t rows,
                         uint32_t inner, uint32_t cols);
pgpu_buffer *pgpu_transpose(pgpu_buffer *a, uint32_t rows, uint32_t cols);
pgpu_buffer *pgpu_add_row(pgpu_buffer *a, pgpu_buffer *row, uint32_t rows, uint32_t cols);
pgpu_buffer *pgpu_row_norms(pgpu_buffer *a, uint32_t rows, uint32_t cols);
/* Multiply-adds in one matmul submission; larger products are split so that
 * slow GPUs stay below the driver's watchdog. Tests lower it. */
extern uint64_t pgpu_matmul_budget;

/* Images: u32 pixels 0xRRGGBBAA, the packing POORIA Graphics and Game use. */
typedef enum { PGPU_GRAY, PGPU_INVERT, PGPU_THRESHOLD, PGPU_ADJUST,
               PGPU_PIXEL_COUNT } pgpu_pixel_op;
const char *pgpu_pixel_name(int op);
pgpu_buffer *pgpu_pixels(pgpu_pixel_op op, pgpu_buffer *img, float a, float b);
/* weights: an f32 buffer, kw * kh of them, both odd. Edges are clamped and
 * alpha is kept. */
pgpu_buffer *pgpu_convolve(pgpu_buffer *img, uint32_t w, uint32_t h,
                           pgpu_buffer *weights, uint32_t kw, uint32_t kh, float bias);
pgpu_buffer *pgpu_sobel(pgpu_buffer *img, uint32_t w, uint32_t h);
pgpu_buffer *pgpu_resize(pgpu_buffer *img, uint32_t w, uint32_t h,
                         uint32_t to_w, uint32_t to_h, bool smooth);

/* ---- profiling -------------------------------------------------------- */
typedef struct {
  char name[48];
  int64_t calls;
  double total_ms, min_ms, max_ms;
} pgpu_profile_row;
void pgpu_profile_start(pgpu_device *d);     /* clears earlier results */
void pgpu_profile_stop(pgpu_device *d);
/* true: times come from the GPU's own timestamps; false: from the host clock */
bool pgpu_profile_on_device(const pgpu_device *d);
/* Waits for outstanding work. Rows belong to the device, slowest first. */
int pgpu_profile_rows(pgpu_device *d, const pgpu_profile_row **rows);

double pgpu_now_ms(void);

#endif
