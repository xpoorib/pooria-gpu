/* The CPU backend: the C half of every built-in operation, and a device whose
 * work is done as soon as it is asked for. Written to be plainly right rather
 * than fast; only matmul is arranged for the cache. */
#include "pgpu_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float f32(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
#define CPU(name) static void name(void *const *b, const uint32_t *p)

/* GCC's -O2 leaves simple float loops scalar; clang vectorises them. */
#if defined(__GNUC__) && !defined(__clang__)
#define HOT __attribute__((optimize("O3")))
#else
#define HOT
#endif

/* ---- element-wise --------------------------------------------------------- */
#define EACH(expr) \
  for (uint32_t i = 0; i < p[0]; i++) out[i] = (expr)
#define BINARY(name, expr) \
  HOT CPU(name) { const float *x = b[0], *y = b[1]; float *restrict out = b[2]; EACH(expr); }
#define UNARY(name, expr) \
  HOT CPU(name) { const float *x = b[0]; float *restrict out = b[1]; \
                  const float a = f32(p[1]), c = f32(p[2]); (void)a; (void)c; EACH(expr); }
BINARY(c_add, x[i] + y[i])
BINARY(c_sub, x[i] - y[i])
BINARY(c_mul, x[i] * y[i])
BINARY(c_div, x[i] / y[i])
BINARY(c_min, y[i] < x[i] ? y[i] : x[i])
BINARY(c_max, y[i] > x[i] ? y[i] : x[i])
BINARY(c_pow, powf(x[i], y[i]))
static float between(float v, float low, float high) {
  v = v > low ? v : low;
  return v < high ? v : high;
}
UNARY(c_neg, -x[i])
UNARY(c_abs, fabsf(x[i]))
UNARY(c_sqrt, sqrtf(x[i]))
UNARY(c_exp, expf(x[i]))
UNARY(c_log, logf(x[i]))
UNARY(c_sin, sinf(x[i]))
UNARY(c_cos, cosf(x[i]))
UNARY(c_tanh, tanhf(between(x[i], -20, 20)))
UNARY(c_sigmoid, 1.0f / (1.0f + expf(-between(x[i], -80, 80))))
UNARY(c_relu, x[i] > 0 ? x[i] : 0)
UNARY(c_floor, floorf(x[i]))
UNARY(c_square, x[i] * x[i])
UNARY(c_scale, x[i] * a + c)
UNARY(c_clamp, between(x[i], a, c))
HOT CPU(c_axpy) {
  const float *x = b[0], *y = b[1];
  float *restrict out = b[2];
  const float a = f32(p[1]);
  EACH(a * x[i] + y[i]);
}
CPU(c_range) {
  float *out = b[0];
  const float start = f32(p[1]), step = f32(p[2]);
  EACH(start + step * (float)i);
}
static uint32_t pcg(uint32_t v) {
  uint32_t s = v * 747796405u + 2891336453u;
  uint32_t w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
  return (w >> 22) ^ w;
}
CPU(c_random) {
  float *out = b[0];
  const uint32_t key = pcg(p[1]);
  EACH((float)(pcg(i + key) >> 8) * 0x1p-24f);
}

/* ---- reductions ----------------------------------------------------------- */
/* Accumulating in double makes these the accurate answer the GPU's tree sum is
 * judged by. */
#define REDUCE(name, first, join) \
  CPU(name) { \
    const float *x = b[0]; \
    double acc = (first); \
    for (uint32_t i = 0; i < p[0]; i++) acc = (join); \
    *(float *)b[1] = (float)acc; \
  }
REDUCE(c_sum, 0, acc + x[i])
REDUCE(c_product, 1, acc * x[i])
REDUCE(c_least, x[0], x[i] < acc ? x[i] : acc)
REDUCE(c_greatest, x[0], x[i] > acc ? x[i] : acc)
CPU(c_dot) {
  const float *x = b[0], *y = b[2];
  double acc = 0;
  for (uint32_t i = 0; i < p[0]; i++) acc += (double)x[i] * y[i];
  *(float *)b[1] = (float)acc;
}
static void arg(void *const *b, uint32_t n, float sign) {
  const float *x = b[0];
  uint32_t best = 0, *out = b[1];
  for (uint32_t i = 1; i < n; i++)
    if (sign * x[i] > sign * x[best]) best = i;
  out[0] = best;
  memcpy(&out[1], &x[best], 4);
}
CPU(c_argmin) { arg(b, p[0], -1); }
CPU(c_argmax) { arg(b, p[0], 1); }

/* ---- matrices ------------------------------------------------------------- */
HOT CPU(c_matmul) {
  const float *a = b[0], *m = b[1];
  float *c = b[2];
  const size_t rows = p[0], inner = p[1], cols = p[2];
  memset(c, 0, rows * cols * sizeof *c);
  /* 64 rows of the right side at a time stay in the cache */
  for (size_t from = 0; from < inner; from += 64) {
    size_t to = from + 64 < inner ? from + 64 : inner;
    for (size_t r = 0; r < rows; r++) {
      float *restrict line = c + r * cols;
      for (size_t k = from; k < to; k++) {
        const float v = a[r * inner + k], *right = m + k * cols;
        for (size_t j = 0; j < cols; j++) line[j] += v * right[j];
      }
    }
  }
}
CPU(c_transpose) {
  const float *a = b[0];
  float *out = b[1];
  const size_t rows = p[0], cols = p[1];
  for (size_t r = 0; r < rows; r++)
    for (size_t c = 0; c < cols; c++) out[c * rows + r] = a[r * cols + c];
}
CPU(c_add_row) {
  const float *a = b[0], *row = b[1];
  float *out = b[2];
  EACH(a[i] + row[i % p[1]]);
}
CPU(c_row_norms) {
  const float *a = b[0];
  float *out = b[1];
  for (size_t r = 0; r < p[0]; r++) {
    double sum = 0;
    for (size_t c = 0; c < p[1]; c++) sum += (double)a[r * p[1] + c] * a[r * p[1] + c];
    out[r] = (float)sqrt(sum);
  }
}

/* ---- images --------------------------------------------------------------- */
static uint32_t luma(uint32_t c) {
  return ((c >> 24) * 299 + ((c >> 16) & 255) * 587 + ((c >> 8) & 255) * 114) / 1000;
}
static uint32_t grey(uint32_t v, uint32_t c) { return v * 0x01010100u + (c & 255); }
static uint32_t to_byte(float v) { return (uint32_t)(between(v, 0, 255) + 0.5f); }
#define PIXELS(name, expr) \
  CPU(name) { const uint32_t *img = b[0]; uint32_t *out = b[1]; \
              for (uint32_t i = 0; i < p[0]; i++) { const uint32_t c = img[i]; out[i] = (expr); } }
PIXELS(c_gray, grey(luma(c), c))
PIXELS(c_invert, c ^ 0xffffff00u)
PIXELS(c_threshold, grey(luma(c) >= (uint32_t)f32(p[1]) ? 255 : 0, c))
static uint32_t level(uint32_t v, const uint32_t *p) {
  return to_byte(((float)v - 127.5f) * f32(p[2]) + 127.5f + f32(p[1]));
}
PIXELS(c_adjust, (level(c >> 24, p) << 24) | (level((c >> 16) & 255, p) << 16) |
                     (level((c >> 8) & 255, p) << 8) | (c & 255))

static int inside(int v, int size) { return v < 0 ? 0 : v >= size ? size - 1 : v; }
CPU(c_convolve) {
  const uint32_t *img = b[0];
  const float *weights = b[1];
  uint32_t *out = b[2];
  const int w = (int)p[0], h = (int)p[1], kw = (int)p[2], kh = (int)p[3];
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      float r = f32(p[4]), g = r, bl = r;
      for (int j = 0; j < kh; j++)
        for (int i = 0; i < kw; i++) {
          uint32_t c = img[(size_t)inside(y + j - kh / 2, h) * w + inside(x + i - kw / 2, w)];
          float k = weights[j * kw + i];
          r += (float)(c >> 24) * k;
          g += (float)((c >> 16) & 255) * k;
          bl += (float)((c >> 8) & 255) * k;
        }
      size_t at = (size_t)y * w + x;
      out[at] = (to_byte(r) << 24) | (to_byte(g) << 16) | (to_byte(bl) << 8) | (img[at] & 255);
    }
}
CPU(c_sobel) {
  const uint32_t *img = b[0];
  uint32_t *out = b[1];
  const int w = (int)p[0], h = (int)p[1];
#define L(dx, dy) (int)luma(img[(size_t)inside(y + (dy), h) * w + inside(x + (dx), w)])
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      int nw = L(-1, -1), n = L(0, -1), ne = L(1, -1), we = L(-1, 0), e = L(1, 0),
          sw = L(-1, 1), s = L(0, 1), se = L(1, 1);
      int gx = (ne + 2 * e + se) - (nw + 2 * we + sw), gy = (sw + 2 * s + se) - (nw + 2 * n + ne);
      size_t at = (size_t)y * w + x;
      out[at] = grey(to_byte(sqrtf((float)(gx * gx + gy * gy))), img[at]);
    }
#undef L
}
static void place(uint32_t at, uint32_t size, uint32_t to_size, size_t *low, size_t *high,
                  float *blend) {
  int32_t den = (int32_t)(2 * to_size);
  int32_t num = (int32_t)((2 * at + 1) * size) - (int32_t)to_size;
  *low = *high = 0;
  *blend = 0;
  if (num <= 0) return;
  *low = (size_t)(num / den);
  *high = *low + 1 < size ? *low + 1 : size - 1;
  *blend = (float)(num % den) / (float)den;
}
CPU(c_resize) {
  const uint32_t *img = b[0];
  uint32_t *out = b[1];
  const uint32_t w = p[0], h = p[1], to_w = p[2], to_h = p[3];
  for (uint32_t y = 0; y < to_h; y++)
    for (uint32_t x = 0; x < to_w; x++) {
      size_t at = (size_t)y * to_w + x;
      if (!p[4]) {
        out[at] = img[(size_t)((2 * y + 1) * h / (2 * to_h)) * w + (2 * x + 1) * w / (2 * to_w)];
        continue;
      }
      size_t x0, x1, y0, y1;
      float fx, fy;
      place(x, w, to_w, &x0, &x1, &fx);
      place(y, h, to_h, &y0, &y1, &fy);
      uint32_t v = 0;
      for (int s = 24; s >= 0; s -= 8) {
#define C(px, py) (float)((img[(py) * w + (px)] >> s) & 255)
        float top = C(x0, y0) * (1 - fx) + C(x1, y0) * fx;
        float bottom = C(x0, y1) * (1 - fx) + C(x1, y1) * fx;
#undef C
        v |= (uint32_t)(top * (1 - fy) + bottom * fy + 0.5f) << s;
      }
      out[at] = v;
    }
}

/* In the order of the OP_ numbers. */
static const pgpu_cpu_fn functions[OP_COUNT] = {
    c_add, c_sub, c_mul, c_div, c_min, c_max, c_pow,
    c_neg, c_abs, c_sqrt, c_exp, c_log, c_sin, c_cos, c_tanh, c_sigmoid, c_relu, c_floor,
    c_square, c_scale, c_clamp,
    c_sum, c_product, c_least, c_greatest, c_dot,
    c_gray, c_invert, c_threshold, c_adjust,
    [OP_ARGMIN] = c_argmin, [OP_ARGMAX] = c_argmax, [OP_AXPY] = c_axpy, [OP_RANGE] = c_range,
    [OP_RANDOM] = c_random, [OP_MATMUL] = c_matmul, [OP_TRANSPOSE] = c_transpose,
    [OP_ADD_ROW] = c_add_row, [OP_ROW_NORMS] = c_row_norms, [OP_CONVOLVE] = c_convolve,
    [OP_SOBEL] = c_sobel, [OP_RESIZE] = c_resize};
pgpu_cpu_fn pgpu_op_cpu(int op) { return functions[op]; }

/* ---- the device ----------------------------------------------------------- */
static bool cpu_open(pgpu_device *d) { (void)d; return true; }
static void cpu_close(pgpu_device *d) { (void)d; }
static bool cpu_wait(pgpu_device *d) { (void)d; return true; }
static bool cpu_buffer_new(pgpu_buffer *b) {
  b->mem = calloc((size_t)b->length, 4);
  if (b->mem) return true;
  return pgpu_fail("gpu.memory", "the host has no %llu bytes left",
                   (unsigned long long)b->length * 4);
}
static void cpu_buffer_free(pgpu_buffer *b) { free(b->mem); }
static bool cpu_write(pgpu_buffer *b, uint64_t at, const void *data, uint64_t bytes) {
  memcpy((char *)b->mem + at, data, (size_t)bytes);
  return true;
}
static bool cpu_copy(pgpu_buffer *to, uint64_t to_at, pgpu_buffer *from, uint64_t from_at,
                     uint64_t bytes) {
  return cpu_write(to, to_at, (char *)from->mem + from_at, bytes);
}
static bool cpu_read_start(pgpu_readback *r, pgpu_buffer *b, uint64_t at) {
  r->mem = malloc((size_t)r->count * 4);
  if (!r->mem) return pgpu_fail("gpu.memory", "out of memory");
  memcpy(r->mem, (char *)b->mem + at, (size_t)r->count * 4);
  r->state = 1;
  return true;
}
static bool cpu_read_ready(pgpu_readback *r) { (void)r; return true; }
static bool cpu_read_finish(pgpu_readback *r, void *data) {
  memcpy(data, r->mem, (size_t)r->count * 4);
  return true;
}
static void cpu_read_free(pgpu_readback *r) { free(r->mem); }
static bool cpu_fence(pgpu_fence *f) { return f->done = true; }
static void cpu_fence_free(pgpu_fence *f) { (void)f; }
static bool cpu_kernel_new(pgpu_kernel *k, const char *wgsl, const char *entry) {
  (void)wgsl; (void)entry;
  return pgpu_fail("gpu.unsupported", "the CPU backend cannot run WGSL (kernel '%s'); give the "
                   "kernel a POORIA fallback", k->name);
}
static void cpu_kernel_free(pgpu_kernel *k) { (void)k; }
static bool cpu_kernel_run(pgpu_kernel *k, pgpu_buffer *const *buffers, int nbuffers,
                           const uint32_t *params, int nparams, const uint32_t groups[3]) {
  (void)buffers; (void)nbuffers; (void)params; (void)nparams; (void)groups;
  return cpu_kernel_new(k, "", "");
}
static bool cpu_op_run(pgpu_device *d, int op, pgpu_buffer *const *buffers, int nbuffers,
                       const uint32_t *params, int nparams, const uint32_t groups[3]) {
  (void)nparams; (void)groups;
  void *mem[PGPU_MAX_BINDINGS];
  for (int i = 0; i < nbuffers; i++) mem[i] = buffers[i]->mem;
  double start = d->profiling ? pgpu_now_ms() : 0;
  functions[op](mem, params);
  if (d->profiling) pgpu_profile_add(d, pgpu_op_name(op), pgpu_now_ms() - start);
  return true;
}
static void cpu_profile_collect(pgpu_device *d) { (void)d; }

const pgpu_backend pgpu_cpu_backend = {
    cpu_open, cpu_close, cpu_buffer_new, cpu_buffer_free, cpu_write, cpu_copy,
    cpu_read_start, cpu_read_ready, cpu_read_finish, cpu_read_free,
    cpu_fence, cpu_fence, cpu_fence, cpu_fence_free, cpu_kernel_new, cpu_kernel_free, cpu_kernel_run,
    cpu_op_run, cpu_wait, cpu_wait, cpu_profile_collect};
