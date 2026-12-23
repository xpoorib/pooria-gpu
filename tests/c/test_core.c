/* Checks the core. Usage: test_core [device choice]
 *
 * First the CPU reference against values worked out by hand, then every
 * operation on the chosen device against that reference, then the lifecycle
 * and error paths. Without a device to compare with it checks the CPU part and
 * says so; POORIA_GPU_REQUIRE=1 turns that into a failure. */
#include "pgpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, failures;
#define CHECK(ok, ...) \
  do { \
    checks++; \
    if (!(ok)) { \
      failures++; \
      printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      printf(__VA_ARGS__); \
      printf("  [%s: %s]\n", pgpu_error_kind(), pgpu_error_text()); \
    } \
  } while (0)

static pgpu_device *cpu, *gpu;

static uint32_t next(void) {  /* xorshift: unrelated to pgpu_random */
  static uint32_t s = 2463534242u;
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}
static float *floats(size_t n, float low, float high) {
  float *v = malloc(n * 4);
  for (size_t i = 0; i < n; i++) v[i] = low + (high - low) * (float)(next() >> 8) / 16777216.0f;
  return v;
}
static uint32_t *pixels(size_t n) {
  uint32_t *v = malloc(n * 4);
  for (size_t i = 0; i < n; i++) v[i] = next();
  return v;
}
static pgpu_buffer *put(pgpu_device *d, pgpu_dtype t, const void *data, size_t n) {
  pgpu_buffer *b = pgpu_buffer_new(d, t, n);
  CHECK(b && pgpu_write(b, 0, data, n), "upload of %zu", n);
  return b;
}
/* Reads and frees. */
static void *get(pgpu_buffer *b) {
  if (!b) return NULL;
  void *v = malloc(pgpu_buffer_length(b) * 4);
  if (!pgpu_read(b, 0, v, pgpu_buffer_length(b))) { free(v); v = NULL; }
  pgpu_buffer_free(b);
  return v;
}

/* Largest error as a fraction of max(|expected|, floor). */
static double worst(const float *got, const float *want, size_t n, double floor_) {
  double w = 0;
  for (size_t i = 0; i < n; i++) {
    if (isnan(want[i]) && isnan(got[i])) continue;
    if (got[i] == want[i]) continue;
    double e = fabs((double)got[i] - want[i]) / fmax(fabs((double)want[i]), floor_);
    if (!(e <= w)) w = e;
  }
  return w;
}
static void close_to(const char *name, float *got, float *want, size_t n, double floor_, double limit) {
  if (!got || !want) { CHECK(false, "%s did not run", name); free(got); free(want); return; }
  double w = worst(got, want, n, floor_);
  CHECK(w <= limit, "%s: error %g over %g", name, w, limit);
  printf("  %-22s n=%-8zu largest error %.2g\n", name, n, w);
  free(got);
  free(want);
}
/* Images: how far a channel may be off. */
static void same_pixels(const char *name, uint32_t *got, uint32_t *want, size_t n, int limit) {
  if (!got || !want) { CHECK(false, "%s did not run", name); free(got); free(want); return; }
  int w = 0;
  size_t off = 0;
  for (size_t i = 0; i < n; i++) {
    off += got[i] != want[i];
    for (int s = 0; s < 32; s += 8) {
      int e = abs((int)((got[i] >> s) & 255) - (int)((want[i] >> s) & 255));
      if (e > w) w = e;
    }
  }
  CHECK(w <= limit, "%s: a channel is off by %d", name, w);
  printf("  %-22s n=%-8zu pixels that differ %zu, by at most %d\n", name, n, off, w);
  free(got);
  free(want);
}

/* ---- the reference by hand ------------------------------------------------ */
#define N(a) (sizeof(a) / sizeof *(a))
static void expect(const char *name, pgpu_buffer *b, const float *want, size_t n) {
  CHECK(b && pgpu_buffer_length(b) == n, "%s: wrong length", name);
  float *got = get(b);
  CHECK(got && worst(got, want, n, 1) < 1e-6, "%s: got %g...", name, got ? (double)got[0] : 0);
  free(got);
}
static void expect_px(const char *name, pgpu_buffer *b, const uint32_t *want, size_t n) {
  uint32_t *got = get(b);
  CHECK(got && !memcmp(got, want, n * 4), "%s: got %08x...", name, got ? got[0] : 0);
  free(got);
}
#define F(...) (const float[]){__VA_ARGS__}, N(((const float[]){__VA_ARGS__}))
#define P(...) (const uint32_t[]){__VA_ARGS__}, N(((const uint32_t[]){__VA_ARGS__}))

static void by_hand(pgpu_device *d) {
  pgpu_buffer *x = put(d, PGPU_F32, F(1, -2, 3, 4)), *y = put(d, PGPU_F32, F(2, 3, -1, 0.5f));
  expect("add", pgpu_binary(PGPU_ADD, x, y), F(3, 1, 2, 4.5f));
  expect("sub", pgpu_binary(PGPU_SUB, x, y), F(-1, -5, 4, 3.5f));
  expect("mul", pgpu_binary(PGPU_MUL, x, y), F(2, -6, -3, 2));
  expect("div", pgpu_binary(PGPU_DIV, x, y), F(0.5f, -2.0f / 3, -3, 8));
  expect("min", pgpu_binary(PGPU_MIN, x, y), F(1, -2, -1, 0.5f));
  expect("max", pgpu_binary(PGPU_MAX, x, y), F(2, 3, 3, 4));
  expect("pow", pgpu_binary(PGPU_POW, x, y), F(1, -8, 1.0f / 3, 2));
  expect("axpy", pgpu_axpy(2, x, y), F(4, -1, 5, 8.5f));
  expect("neg", pgpu_unary(PGPU_NEG, x, 0, 0), F(-1, 2, -3, -4));
  expect("abs", pgpu_unary(PGPU_ABS, x, 0, 0), F(1, 2, 3, 4));
  expect("relu", pgpu_unary(PGPU_RELU, x, 0, 0), F(1, 0, 3, 4));
  expect("square", pgpu_unary(PGPU_SQUARE, x, 0, 0), F(1, 4, 9, 16));
  expect("scale", pgpu_unary(PGPU_SCALE, x, 10, 1), F(11, -19, 31, 41));
  expect("clamp", pgpu_unary(PGPU_CLAMP, x, 0, 3), F(1, 0, 3, 3));
  expect("floor", pgpu_unary(PGPU_FLOOR, y, 0, 0), F(2, 3, -1, 0));
  expect("exp", pgpu_unary(PGPU_EXP, x, 0, 0), F(2.7182818f, 0.13533528f, 20.085537f, 54.59815f));
  expect("sigmoid", pgpu_unary(PGPU_SIGMOID, x, 0, 0), F(0.7310586f, 0.11920292f, 0.95257413f, 0.98201379f));
  expect("tanh", pgpu_unary(PGPU_TANH, x, 0, 0), F(0.76159416f, -0.96402758f, 0.99505475f, 0.9993293f));
  expect("range", pgpu_range(d, 4, 1, 0.5f), F(1, 1.5f, 2, 2.5f));
  expect("sum", pgpu_reduce(PGPU_SUM, x, NULL), F(6));
  expect("product", pgpu_reduce(PGPU_PRODUCT, x, NULL), F(-24));
  expect("least", pgpu_reduce(PGPU_LEAST, x, NULL), F(-2));
  expect("greatest", pgpu_reduce(PGPU_GREATEST, x, NULL), F(4));
  expect("dot", pgpu_reduce(PGPU_DOT, x, y), F(-5));
  uint32_t *a = get(pgpu_arg(false, x));
  CHECK(a && a[0] == 1, "argmin");
  free(a);
  a = get(pgpu_arg(true, x));
  CHECK(a && a[0] == 3, "argmax");
  free(a);
  pgpu_buffer_free(x);
  pgpu_buffer_free(y);

  pgpu_buffer *m = put(d, PGPU_F32, F(1, 2, 3, 4, 5, 6)), *k = put(d, PGPU_F32, F(7, 8, 9, 10, 11, 12));
  expect("matmul 2x3 * 3x2", pgpu_matmul(m, k, 2, 3, 2), F(58, 64, 139, 154));
  expect("transpose 2x3", pgpu_transpose(m, 2, 3), F(1, 4, 2, 5, 3, 6));
  pgpu_buffer *row = put(d, PGPU_F32, F(10, 20, 30));
  expect("add_row", pgpu_add_row(m, row, 2, 3), F(11, 22, 33, 14, 25, 36));
  expect("row_norms", pgpu_row_norms(m, 2, 3), F(3.7416574f, 8.7749644f));
  pgpu_buffer_free(m);
  pgpu_buffer_free(k);
  pgpu_buffer_free(row);

  pgpu_buffer *img = put(d, PGPU_U32, P(0xff0000ff, 0x00ff0080, 0x0000ffff, 0x64646400));
  expect_px("gray", pgpu_pixels(PGPU_GRAY, img, 0, 0), P(0x4c4c4cff, 0x95959580, 0x1d1d1dff, 0x64646400));
  expect_px("invert", pgpu_pixels(PGPU_INVERT, img, 0, 0), P(0x00ffffff, 0xff00ff80, 0xffff00ff, 0x9b9b9b00));
  expect_px("threshold", pgpu_pixels(PGPU_THRESHOLD, img, 100, 0), P(0x000000ff, 0xffffff80, 0x000000ff, 0xffffff00));
  expect_px("adjust", pgpu_pixels(PGPU_ADJUST, img, 10, 1), P(0xff0a0aff, 0x0aff0a80, 0x0a0affff, 0x6e6e6e00));
  expect_px("resize", pgpu_resize(img, 2, 2, 1, 1, true), P(0x595959a0));
  pgpu_buffer_free(img);
}

/* ---- device against reference --------------------------------------------- */
static void elementwise(size_t n) {
  /* Limits follow the WGSL accuracy rules: add, sub and mul are correctly
   * rounded, the rest is not. Domains stay where the rules promise anything. */
  static const double binary_limit[] = {0, 0, 0, 1e-6, 0, 0, 1e-4};
  for (int op = 0; op < PGPU_BINARY_COUNT; op++) {
    float *a = floats(n, op == PGPU_POW ? 0.1f : -50, 50), *b = floats(n, op == PGPU_DIV ? 0.5f : -4, 4);
    pgpu_buffer *r[2];
    pgpu_device *d[2] = {gpu, cpu};
    for (int i = 0; i < 2; i++) {
      pgpu_buffer *x = put(d[i], PGPU_F32, a, n), *y = put(d[i], PGPU_F32, b, n);
      r[i] = pgpu_binary((pgpu_binary_op)op, x, y);
      pgpu_buffer_free(x);
      pgpu_buffer_free(y);
    }
    close_to(pgpu_binary_name(op), get(r[0]), get(r[1]), n, 1e-3, binary_limit[op]);
    free(a);
    free(b);
  }
  static const struct { float low, high; double floor_, limit; } unary[] = {
      [PGPU_NEG] = {-9, 9, 1, 0}, [PGPU_ABS] = {-9, 9, 1, 0}, [PGPU_SQRT] = {0, 1e4f, 1, 1e-6},
      [PGPU_EXP] = {-20, 20, 1e-9, 1e-5}, [PGPU_LOG] = {1e-3f, 1e4f, 1, 1e-5},
      [PGPU_SIN] = {-3.14f, 3.14f, 1, 1e-3}, [PGPU_COS] = {-3.14f, 3.14f, 1, 1e-3},
      [PGPU_TANH] = {-30, 30, 1, 1e-4}, [PGPU_SIGMOID] = {-90, 90, 1, 1e-5},
      [PGPU_RELU] = {-9, 9, 1, 0}, [PGPU_FLOOR] = {-9, 9, 1, 0}, [PGPU_SQUARE] = {-9, 9, 1, 0},
      [PGPU_SCALE] = {-9, 9, 1, 1e-6}, [PGPU_CLAMP] = {-9, 9, 1, 0}};
  for (int op = 0; op < PGPU_UNARY_COUNT; op++) {
    float *a = floats(n, unary[op].low, unary[op].high);
    pgpu_buffer *r[2];
    pgpu_device *d[2] = {gpu, cpu};
    for (int i = 0; i < 2; i++) {
      pgpu_buffer *x = put(d[i], PGPU_F32, a, n);
      r[i] = pgpu_unary((pgpu_unary_op)op, x, -2.5f, 3.5f);
      pgpu_buffer_free(x);
    }
    close_to(pgpu_unary_name(op), get(r[0]), get(r[1]), n, unary[op].floor_, unary[op].limit);
    free(a);
  }
  close_to("range", get(pgpu_range(gpu, n, -3, 0.25f)), get(pgpu_range(cpu, n, -3, 0.25f)), n, 1, 1e-6);
  close_to("random", get(pgpu_random(gpu, n, 7)), get(pgpu_random(cpu, n, 7)), n, 1, 0);
}

/* The product in f32, folded in the order reduce.wgsl folds it. A long product
 * drifts from the double-precision reference by rounding alone; this shows that
 * the drift is all there is, which a wider tolerance would not. */
static float tree_product(const float *x, size_t n) {
  float *v = malloc(n * 4);
  memcpy(v, x, n * 4);
  while (n > 1) {
    size_t groups = (n + 4095) / 4096;
    for (size_t g = 0; g < groups; g++) {
      float lanes[64], total = 1;
      for (size_t l = 0; l < 64; l++) {
        lanes[l] = 1;
        for (size_t i = g * 4096 + l; i < n && i < (g + 1) * 4096; i += 64) lanes[l] *= v[i];
      }
      for (size_t l = 0; l < 64; l++) total *= lanes[l];
      v[g] = total;
    }
    n = groups;
  }
  float r = v[0];
  free(v);
  return r;
}

static void reductions(size_t n) {
  float *a = floats(n, -1, 1), *b = floats(n, -1, 1);
  for (int op = 0; op < PGPU_REDUCE_COUNT; op++) {
    float r[2] = {0, 0};
    pgpu_device *d[2] = {gpu, cpu};
    for (int i = 0; i < 2; i++) {
      pgpu_buffer *x = put(d[i], PGPU_F32, a, n), *y = put(d[i], PGPU_F32, b, n);
      if (op == PGPU_PRODUCT) {  /* factors near 1, so the product stays finite */
        pgpu_buffer *near = pgpu_unary(PGPU_SCALE, x, 1e-3f, 1);
        pgpu_buffer_free(x);
        x = near;
        if (i == 1) {
          float *factors = malloc(n * 4);
          CHECK(pgpu_read(x, 0, factors, n), "factors");
          float want = tree_product(factors, n);
          CHECK(fabsf(r[0] - want) <= 1e-6f, "product of %zu: %.9g instead of %.9g", n, (double)r[0], (double)want);
          free(factors);
        }
      }
      pgpu_buffer *out = pgpu_reduce((pgpu_reduce_op)op, x, y);
      CHECK(out && pgpu_read(out, 0, &r[i], 1), "%s of %zu", pgpu_reduce_name(op), n);
      pgpu_buffer_free(out);
      pgpu_buffer_free(x);
      pgpu_buffer_free(y);
    }
    /* sums of n values in [-1, 1]: the error grows with the values added */
    double scale = op == PGPU_SUM || op == PGPU_DOT ? fmax(1, sqrt((double)n)) : 1;
    double limit = op == PGPU_LEAST || op == PGPU_GREATEST ? 0 : 1e-5;
    if (op == PGPU_PRODUCT) limit = (double)(n + 16) * 0x1p-24;  /* half an ulp each */
    double e = fabs((double)r[0] - r[1]) / scale;
    CHECK(e <= limit, "%s of %zu: %.9g instead of %.9g", pgpu_reduce_name(op), n, (double)r[0], (double)r[1]);
  }
  /* repeated values: the first one must win on both */
  for (size_t i = 0; i < n; i++) a[i] = floorf(a[i] * 8);
  for (int largest = 0; largest < 2; largest++) {
    pgpu_buffer *x = put(gpu, PGPU_F32, a, n), *y = put(cpu, PGPU_F32, a, n);
    uint32_t *g = get(pgpu_arg(largest, x)), *c = get(pgpu_arg(largest, y));
    CHECK(g && c && g[0] == c[0] && g[1] == c[1], "arg of %zu: %u instead of %u", n, g ? g[0] : 0, c ? c[0] : 0);
    free(g);
    free(c);
    pgpu_buffer_free(x);
    pgpu_buffer_free(y);
  }
  free(a);
  free(b);
}

static void matrices(uint32_t rows, uint32_t inner, uint32_t cols) {
  float *a = floats((size_t)rows * inner, -1, 1), *b = floats((size_t)inner * cols, -1, 1);
  float *line = floats(inner, -1, 1);
  void *r[4][2];
  pgpu_device *d[2] = {gpu, cpu};
  for (int i = 0; i < 2; i++) {
    pgpu_buffer *x = put(d[i], PGPU_F32, a, (size_t)rows * inner),
                *y = put(d[i], PGPU_F32, b, (size_t)inner * cols), *z = put(d[i], PGPU_F32, line, inner);
    r[0][i] = get(pgpu_matmul(x, y, rows, inner, cols));
    r[1][i] = get(pgpu_transpose(x, rows, inner));
    r[2][i] = get(pgpu_add_row(x, z, rows, inner));
    r[3][i] = get(pgpu_row_norms(x, rows, inner));
    pgpu_buffer_free(x);
    pgpu_buffer_free(y);
    pgpu_buffer_free(z);
  }
  char name[64];
  snprintf(name, sizeof name, "matmul %ux%ux%u", rows, inner, cols);
  close_to(name, r[0][0], r[0][1], (size_t)rows * cols, sqrt(inner), 1e-5);
  close_to("transpose", r[1][0], r[1][1], (size_t)rows * inner, 1, 0);
  close_to("add_row", r[2][0], r[2][1], (size_t)rows * inner, 1, 0);
  close_to("row_norms", r[3][0], r[3][1], rows, 1, 1e-5);
  free(a);
  free(b);
  free(line);
}

static void images(uint32_t w, uint32_t h) {
  size_t n = (size_t)w * h;
  uint32_t *img = pixels(n);
  float weights[25];
  for (int i = 0; i < 25; i++) weights[i] = 1.0f / 25;
  static const char *const names[] = {"gray", "invert", "threshold", "adjust", "blur 5x5", "sharpen 3x3",
                                      "sobel", "resize up", "resize down", "resize nearest"};
  static const float sharpen[9] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
  static const int limit[] = {0, 0, 0, 1, 1, 0, 1, 1, 1, 0};
  uint32_t *r[10][2];
  size_t length[10];
  pgpu_device *d[2] = {gpu, cpu};
  for (int i = 0; i < 2; i++) {
    pgpu_buffer *x = put(d[i], PGPU_U32, img, n), *k = put(d[i], PGPU_F32, weights, 25),
                *s = put(d[i], PGPU_F32, sharpen, 9);
    pgpu_buffer *out[10] = {pgpu_pixels(PGPU_GRAY, x, 0, 0), pgpu_pixels(PGPU_INVERT, x, 0, 0),
        pgpu_pixels(PGPU_THRESHOLD, x, 128, 0), pgpu_pixels(PGPU_ADJUST, x, 12.25f, 1.3f),
        pgpu_convolve(x, w, h, k, 5, 5, 0), pgpu_convolve(x, w, h, s, 3, 3, 0), pgpu_sobel(x, w, h),
        pgpu_resize(x, w, h, w * 2 + 1, h * 3, true), pgpu_resize(x, w, h, w / 2 + 1, h / 3 + 1, true),
        pgpu_resize(x, w, h, w + 7, h / 2 + 1, false)};
    for (int j = 0; j < 10; j++) {
      length[j] = out[j] ? pgpu_buffer_length(out[j]) : 0;
      r[j][i] = get(out[j]);
    }
    pgpu_buffer_free(x);
    pgpu_buffer_free(k);
    pgpu_buffer_free(s);
  }
  printf(" images %u x %u\n", w, h);
  for (int j = 0; j < 10; j++) same_pixels(names[j], r[j][0], r[j][1], length[j], limit[j]);
  free(img);
}

/* ---- lifecycle and errors, on any device ----------------------------------- */
#define FAILS(kind, call) \
  CHECK(!(call) && !strcmp(pgpu_error_kind(), kind), "expected %s from %s", kind, #call)

static void lifecycle(pgpu_device *d) {
  int64_t buffers = pgpu_device_stats(d)->buffers;
  uint64_t bytes = pgpu_device_stats(d)->bytes;
  pgpu_buffer *z = pgpu_buffer_new(d, PGPU_I32, 1000);
  int32_t v[1000], w[4] = {5, -6, 7, -8};
  CHECK(pgpu_read(z, 0, v, 1000) && v[0] == 0 && v[999] == 0, "a new buffer is not zero");
  CHECK(pgpu_write(z, 996, w, 4) && pgpu_read(z, 995, v, 5) && v[0] == 0 && v[1] == 5 && v[4] == -8, "partial write");
  CHECK(pgpu_device_stats(d)->bytes == bytes + 4000, "bytes in use");
  pgpu_buffer *c = pgpu_buffer_new(d, PGPU_I32, 10);
  CHECK(pgpu_copy(c, 2, z, 996, 4) && pgpu_read(c, 0, v, 10) && v[1] == 0 && v[2] == 5 && v[5] == -8 && v[6] == 0, "copy");
  FAILS("gpu.value", pgpu_copy(c, 8, z, 0, 4));
  FAILS("gpu.value", pgpu_copy(c, 0, c, 4, 2));
  FAILS("gpu.value", pgpu_write(z, 998, w, 4));
  FAILS("gpu.value", pgpu_write(z, UINT64_MAX, w, 4));
  FAILS("gpu.value", pgpu_read(z, 1000, v, 1));
  FAILS("gpu.value", pgpu_read(z, 0, v, 0));
  FAILS("gpu.value", pgpu_buffer_new(d, PGPU_F32, 0));
  FAILS("gpu.memory", pgpu_buffer_new(d, PGPU_F32, 1ull << 40));
  FAILS("gpu.value", pgpu_unary(PGPU_NEG, z, 0, 0));
  FAILS("gpu.value", pgpu_open(99));
  FAILS("gpu.value", pgpu_choose("fast") >= 0);

  /* a write after an operation must not change what the operation saw */
  float one[3] = {1, 2, 3}, two[3] = {10, 20, 30}, got[3];
  pgpu_buffer *x = put(d, PGPU_F32, one, 3), *y = pgpu_unary(PGPU_SCALE, x, 2, 0);
  CHECK(pgpu_write(x, 0, two, 3), "write after use");
  pgpu_buffer *sum = pgpu_binary(PGPU_ADD, x, y);
  /* freeing buffers the queue still needs is allowed */
  pgpu_buffer_free(x);
  pgpu_buffer_free(y);
  CHECK(pgpu_read(sum, 0, got, 3) && got[0] == 12 && got[2] == 36, "order of writes: %g", (double)got[0]);

  /* a read-back sees the buffer as it was when the read started */
  pgpu_readback *r = pgpu_read_start(sum, 0, 3);
  CHECK(r && pgpu_write(sum, 0, one, 3), "read start");
  double limit = pgpu_now_ms() + 10000;
  while (!pgpu_read_ready(r) && pgpu_now_ms() < limit) {}
  CHECK(pgpu_read_ready(r) && pgpu_read_finish(r, got) && got[0] == 12, "asynchronous read");
  CHECK(pgpu_read_finish(r, got) && got[2] == 36, "finishing a read twice");
  pgpu_read_free(r);
  r = pgpu_read_start(sum, 0, 3);
  pgpu_read_free(r);  /* abandoned */

  pgpu_fence *f = pgpu_fence_new(d);
  while (f && !pgpu_fence_done(f) && pgpu_now_ms() < limit) {}
  CHECK(f && pgpu_fence_done(f) && pgpu_fence_wait(f), "fence");
  pgpu_fence_free(f);
  f = pgpu_fence_new(d);
  CHECK(f && pgpu_fence_wait(f) && pgpu_fence_done(f), "waiting for a fence");
  pgpu_fence_free(f);

  /* several hundred operations cross the batch size */
  pgpu_buffer *acc = put(d, PGPU_F32, F(0, 0, 0));
  for (int i = 0; i < 300; i++) {
    pgpu_buffer *n = pgpu_unary(PGPU_SCALE, acc, 1, 1);
    pgpu_buffer_free(acc);
    acc = n;
  }
  CHECK(pgpu_read(acc, 0, got, 3) && got[1] == 300, "a chain of 300: %g", (double)got[1]);

  pgpu_profile_start(d);
  for (int i = 0; i < 70; i++) pgpu_buffer_free(pgpu_unary(PGPU_SCALE, acc, 1, 1));
  pgpu_buffer_free(pgpu_reduce(PGPU_SUM, acc, NULL));
  const pgpu_profile_row *rows;
  int n = pgpu_profile_rows(d, &rows);
  int64_t scale = 0, reduce = 0;
  for (int i = 0; i < n; i++) {
    if (!strcmp(rows[i].name, "scale")) scale = rows[i].calls;
    if (!strcmp(rows[i].name, "reduce.sum")) reduce = rows[i].calls;
    CHECK(rows[i].total_ms >= rows[i].max_ms && rows[i].max_ms >= rows[i].min_ms && rows[i].min_ms >= 0, "profile times");
  }
  CHECK(n == 2 && scale == 70 && reduce == 1, "profile: %d rows, %lld, %lld", n, (long long)scale, (long long)reduce);
  pgpu_profile_stop(d);

  pgpu_buffer_free(acc);
  pgpu_buffer_free(sum);
  pgpu_buffer_free(z);
  pgpu_buffer_free(c);
  CHECK(pgpu_device_stats(d)->buffers == buffers && pgpu_device_stats(d)->bytes == bytes, "buffers leak");
}

static void kernels(pgpu_device *d) {
  static const char good[] =
      "struct P { k: f32, n: u32 }\n"
      "@group(0) @binding(0) var<storage, read> x: array<f32>;\n"
      "@group(0) @binding(1) var<storage, read_write> y: array<f32>;\n"
      "@group(0) @binding(2) var<uniform> p: P;\n"
      "@compute @workgroup_size(4) fn go(@builtin(global_invocation_id) id: vec3<u32>) {\n"
      "  if (id.x < p.n) { y[id.x] = x[id.x] * p.k; } }\n";
  float in[6] = {1, 2, 3, 4, 5, 6}, out[6], k = 2.5f;
  uint32_t params[2] = {0, 6}, two[3] = {2, 1, 1}, none[3] = {0, 1, 1}, many[3] = {70000, 1, 1};
  memcpy(params, &k, 4);
  pgpu_buffer *x = put(d, PGPU_F32, in, 6), *y = pgpu_buffer_new(d, PGPU_F32, 6);
  pgpu_kernel *g = pgpu_kernel_new(d, "times", good, "go");
  if (pgpu_is_cpu(d)) {
    CHECK(!g && !strcmp(pgpu_error_kind(), "gpu.unsupported"), "WGSL on the CPU backend");
  } else {
    CHECK(g && pgpu_kernel_run(g, (pgpu_buffer *[]){x, y}, 2, params, 2, two) && pgpu_read(y, 0, out, 6) &&
          out[0] == 2.5f && out[5] == 15, "a user kernel");
    FAILS("gpu.kernel", pgpu_kernel_run(g, (pgpu_buffer *[]){x, x}, 2, params, 2, two));
    FAILS("gpu.kernel", pgpu_kernel_run(g, (pgpu_buffer *[]){x}, 1, params, 2, two));
    FAILS("gpu.kernel", pgpu_kernel_run(g, (pgpu_buffer *[]){x, y}, 2, params, 0, two));
    FAILS("gpu.kernel", pgpu_kernel_run(g, (pgpu_buffer *[]){x, y}, 2, params, 2, none));
    FAILS("gpu.kernel", pgpu_kernel_run(g, (pgpu_buffer *[]){x, y}, 2, params, 2, many));
    FAILS("gpu.kernel", pgpu_kernel_new(d, "bad", "fn main( {", "main"));
    printf("  a syntax error reads:\n%s\n", pgpu_error_text());
    FAILS("gpu.kernel", pgpu_kernel_new(d, "missing", good, "main"));
    FAILS("gpu.kernel", pgpu_kernel_new(d, "types",
        "@group(0) @binding(0) var<storage, read_write> x: array<f32>;\n"
        "@compute @workgroup_size(1) fn main() { x[0] = 1u; }", "main"));
    /* after all those errors the device still works */
    CHECK(pgpu_kernel_run(g, (pgpu_buffer *[]){y, x}, 2, params, 2, two) && pgpu_read(x, 0, out, 6) &&
          out[1] == 12.5f, "a kernel after errors");
    pgpu_kernel_free(g);
  }
  pgpu_buffer_free(x);
  pgpu_buffer_free(y);
}

int main(int argc, char **argv) {
  const pgpu_info *list;
  int n = pgpu_devices(&list);
  printf("library: %s\n", *pgpu_webgpu_library() ? pgpu_webgpu_library() : pgpu_webgpu_problem());
  for (int i = 0; i < n; i++)
    printf("device %d: %s | %s | %s | %s | %.0f MiB | %s\n", i, list[i].name, list[i].api,
           pgpu_kind_name(list[i].kind), list[i].driver, (double)list[i].max_buffer_bytes / 1048576.0,
           pgpu_evidence(&list[i]));
  cpu = pgpu_open(pgpu_choose("cpu"));
  CHECK(cpu && pgpu_is_cpu(cpu), "the CPU backend");
  if (!cpu) return 1;
  by_hand(cpu);
  lifecycle(cpu);
  kernels(cpu);
  printf("CPU reference: %d checks, %d failed\n", checks, failures);

  int index = -1;
  if (argc > 1) index = pgpu_choose(argv[1]);
  else if ((index = pgpu_choose("gpu")) < 0) index = pgpu_choose("software");
  if (index < 0 || !(gpu = pgpu_open(index)) || pgpu_is_cpu(gpu)) {
    const char *must = getenv("POORIA_GPU_REQUIRE");
    printf("no GPU or software device to compare with: %s\n", pgpu_error_text());
    pgpu_close(cpu);
    return failures > 0 || (must && *must == '1');
  }
  printf("comparing with: %s (%s, %s)\n", pgpu_device_info(gpu)->name, pgpu_device_info(gpu)->api,
         pgpu_is_hardware(pgpu_device_info(gpu)) ? "hardware" : "software");
  by_hand(gpu);
  lifecycle(gpu);
  kernels(gpu);
  elementwise(5003);
  size_t sizes[] = {1, 2, 63, 64, 65, 4095, 4096, 4097, 100000, 4096 * 64 + 1};
  for (size_t i = 0; i < N(sizes); i++) reductions(sizes[i]);
  matrices(1, 1, 1);
  matrices(17, 5, 33);
  matrices(64, 64, 64);
  matrices(130, 100, 47);
  images(1, 1);
  images(37, 21);
  images(256, 100);
  /* the same products again, cut into many submissions */
  uint64_t budget = pgpu_matmul_budget;
  pgpu_matmul_budget = 1000;
  matrices(130, 100, 47);
  images(37, 21);
  pgpu_matmul_budget = budget;
  /* more than 65535 workgroups, so the index wraps into the second dimension */
  size_t big = 65535u * 256u + 1000;
  close_to("random, 2-D dispatch", get(pgpu_random(gpu, big, 3)), get(pgpu_random(cpu, big, 3)), big, 1, 0);

  /* closing frees what is still alive, with work in flight */
  pgpu_buffer *left = pgpu_random(gpu, 100000, 1);
  pgpu_reduce(PGPU_SUM, left, NULL);
  pgpu_fence_new(gpu);
  pgpu_read_start(left, 0, 100000);
  pgpu_close(gpu);
  gpu = pgpu_open(index);
  CHECK(gpu != NULL, "opening the device again");
  if (gpu) by_hand(gpu);
  pgpu_close(gpu);
  pgpu_close(cpu);
  printf("%d checks, %d failed\n", checks, failures);
  return failures > 0;
}
