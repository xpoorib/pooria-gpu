/* The built-in operations: argument checks, workgroup counts and WGSL source.
 * The C half of each operation is in pgpu_cpu.c. */
#include "pgpu_internal.h"
#include "pgpu_kernels.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- names and shader source --------------------------------------------- */
static const char *const binary_names[] = {"add", "sub", "mul", "div", "min", "max", "pow"};
static const char *const binary_wgsl[] = {"a + b", "a - b", "a * b", "a / b", "min(a, b)",
                                          "max(a, b)", "power(a, b)"};
static const char *const unary_names[] = {"neg", "abs", "sqrt", "exp", "log", "sin", "cos", "tanh",
                                          "sigmoid", "relu", "floor", "square", "scale", "clamp"};
static const char *const unary_wgsl[] = {
    "-v", "abs(v)", "sqrt(v)", "exp(v)", "log(v)", "sin(v)", "cos(v)",
    /* the clamps keep exp() inside the driver out of overflow */
    "tanh(clamp(v, -20.0, 20.0))", "1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)))",
    "max(v, 0.0)", "floor(v)", "v * v", "v * p.a + p.b", "min(max(v, p.a), p.b)"};
static const char *const reduce_names[] = {"sum", "product", "min", "max", "dot"};
static const char *const reduce_join[] = {"a + b", "a * b", "min(a, b)", "max(a, b)", "a + b"};
static const char *const pixel_names[] = {"gray", "invert", "threshold", "adjust"};
static const char *const pixel_wgsl[] = {
    "grey(luma(c), c)", "c ^ 0xffffff00u",
    "grey(select(0u, 255u, luma(c) >= u32(p.a)), c)", "adjust(c)"};
_Static_assert(sizeof binary_wgsl / sizeof *binary_wgsl == PGPU_BINARY_COUNT, "binary table");
_Static_assert(sizeof unary_wgsl / sizeof *unary_wgsl == PGPU_UNARY_COUNT, "unary table");
_Static_assert(sizeof reduce_join / sizeof *reduce_join == PGPU_REDUCE_COUNT, "reduce table");
_Static_assert(sizeof pixel_wgsl / sizeof *pixel_wgsl == PGPU_PIXEL_COUNT, "pixel table");

const char *pgpu_binary_name(int op) { return binary_names[op]; }
const char *pgpu_unary_name(int op) { return unary_names[op]; }
const char *pgpu_reduce_name(int op) { return reduce_names[op]; }
const char *pgpu_pixel_name(int op) { return pixel_names[op]; }

static const struct { const char *name, *wgsl; } plain[] = {
    [OP_ARGMIN] = {"argmin", WGSL_arg}, [OP_ARGMAX] = {"argmax", WGSL_arg},
    [OP_AXPY] = {"axpy", WGSL_axpy}, [OP_RANGE] = {"range", WGSL_range},
    [OP_RANDOM] = {"random", WGSL_random}, [OP_MATMUL] = {"matmul", WGSL_matmul},
    [OP_TRANSPOSE] = {"transpose", WGSL_transpose}, [OP_ADD_ROW] = {"add_row", WGSL_add_row},
    [OP_ROW_NORMS] = {"row_norms", WGSL_row_norms}, [OP_CONVOLVE] = {"convolve", WGSL_convolve},
    [OP_SOBEL] = {"sobel", WGSL_sobel}, [OP_RESIZE] = {"resize", WGSL_resize}};

const char *pgpu_op_name(int op) {
  static char name[32];
  const char *family = "", *member;
  if (op < OP_UNARY) member = binary_names[op - OP_BINARY];
  else if (op < OP_REDUCE) member = unary_names[op - OP_UNARY];
  else if (op < OP_PIXELS) { family = "reduce."; member = reduce_names[op - OP_REDUCE]; }
  else if (op < OP_ARGMIN) { family = "image."; member = pixel_names[op - OP_PIXELS]; }
  else {
    if (op >= OP_CONVOLVE) family = "image.";
    member = plain[op].name;
  }
  snprintf(name, sizeof name, "%s%s", family, member);
  return name;
}

/* Copies a kernel, replacing each $KEY of keys (pairs, NULL-ended). */
static const char *fill(const char *source, const char *const *keys) {
  static char out[8192];
  size_t n = 0;
  while (*source && n < sizeof out - 1) {
    const char *const *k = keys;
    if (*source == '$')
      while (*k && strncmp(source + 1, *k, strlen(*k)) != 0) k += 2;
    if (*source != '$' || !*k) { out[n++] = *source++; continue; }
    source += 1 + strlen(*k);
    size_t len = strlen(k[1]);
    if (len > sizeof out - 1 - n) len = sizeof out - 1 - n;
    memcpy(out + n, k[1], len);
    n += len;
  }
  out[n] = 0;
  return out;
}

const char *pgpu_op_wgsl(int op) {
  if (op < OP_UNARY)
    return fill(WGSL_binary, (const char *[]){"EXPR", binary_wgsl[op - OP_BINARY], NULL});
  if (op < OP_REDUCE)
    return fill(WGSL_unary, (const char *[]){"EXPR", unary_wgsl[op - OP_UNARY], NULL});
  if (op < OP_PIXELS) {
    int r = op - OP_REDUCE;
    bool dot = r == PGPU_DOT;
    /* Folding an element in twice is harmless for min and max, and saves an
     * infinity, which WGSL cannot write. */
    const char *first = r == PGPU_LEAST || r == PGPU_GREATEST
                            ? "x[min(base + lane, p.n - 1u)]"
                            : r == PGPU_PRODUCT ? "1.0" : "0.0";
    return fill(WGSL_reduce, (const char *[]){
        "LOAD", dot ? "x[i] * y[i]" : "x[i]", "FIRST", first, "JOIN", reduce_join[r],
        "EXTRA", dot ? "@group(0) @binding(2) var<storage, read> y: array<f32>;" : "",
        "PARAMS", dot ? "3" : "2", NULL});
  }
  if (op < OP_ARGMIN)
    return fill(WGSL_pixels, (const char *[]){"EXPR", pixel_wgsl[op - OP_PIXELS], NULL});
  if (op == OP_ARGMIN || op == OP_ARGMAX)
    return fill(WGSL_arg, (const char *[]){"BETTER", op == OP_ARGMIN ? "<" : ">", NULL});
  return plain[op].wgsl;
}

/* ---- running ------------------------------------------------------------- */
static uint32_t bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}
static uint32_t ceil_div(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }

static bool run(pgpu_device *d, int op, pgpu_buffer *const *buffers, int nbuffers,
                const uint32_t *params, int nparams, uint32_t gx, uint32_t gy) {
  d->stats.dispatches++;
  return d->be->op_run(d, op, buffers, nbuffers, params, nparams, (uint32_t[3]){gx, gy, 1});
}
/* One workgroup per `each` elements. Beyond the limit of one dimension the
 * groups wrap into the second; the kernels undo that with num_workgroups. */
static bool run_flat(pgpu_device *d, int op, pgpu_buffer *const *buffers, int nbuffers,
                     const uint32_t *params, int nparams, uint64_t n, uint32_t each) {
  uint32_t groups = ceil_div(n, each), limit = d->info.max_workgroups;
  if (groups <= limit) return run(d, op, buffers, nbuffers, params, nparams, groups, 1);
  return run(d, op, buffers, nbuffers, params, nparams, limit, ceil_div(groups, limit));
}
static pgpu_buffer *done(bool ok, pgpu_buffer *out) {
  if (ok) return out;
  pgpu_buffer_free(out);
  return NULL;
}

static bool is(const pgpu_buffer *b, pgpu_dtype t, const char *what) {
  if (b->dtype == t) return true;
  return pgpu_fail("gpu.value", "%s needs %s buffers, not %s", what, pgpu_dtype_name(t),
                   pgpu_dtype_name(b->dtype));
}
static bool pair(const pgpu_buffer *x, const pgpu_buffer *y, const char *what) {
  if (x->res.dev != y->res.dev)
    return pgpu_fail("gpu.value", "%s: the buffers belong to different devices", what);
  return is(x, PGPU_F32, what) && is(y, PGPU_F32, what);
}
static bool same_length(const pgpu_buffer *x, const pgpu_buffer *y, const char *what) {
  if (x->length == y->length) return true;
  return pgpu_fail("gpu.value", "%s: lengths %llu and %llu differ", what,
                   (unsigned long long)x->length, (unsigned long long)y->length);
}
static bool shape(const pgpu_buffer *b, uint32_t rows, uint32_t cols, const char *what) {
  if (rows > 0 && cols > 0 && (uint64_t)rows * cols == b->length) return true;
  return pgpu_fail("gpu.value", "%s: %u x %u does not match a buffer of %llu elements", what, rows,
                   cols, (unsigned long long)b->length);
}

/* ---- element-wise -------------------------------------------------------- */
pgpu_buffer *pgpu_binary(pgpu_binary_op op, pgpu_buffer *x, pgpu_buffer *y) {
  const char *name = binary_names[op];
  if (!pair(x, y, name) || !same_length(x, y, name)) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(x->res.dev, PGPU_F32, x->length);
  if (!out) return NULL;
  return done(run_flat(x->res.dev, OP_BINARY + (int)op, (pgpu_buffer *[]){x, y, out}, 3,
                       (uint32_t[]){(uint32_t)x->length, 0x7fc00000u}, 2, x->length, 256), out);
}
pgpu_buffer *pgpu_unary(pgpu_unary_op op, pgpu_buffer *x, float a, float b) {
  if (!is(x, PGPU_F32, unary_names[op])) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(x->res.dev, PGPU_F32, x->length);
  if (!out) return NULL;
  return done(run_flat(x->res.dev, OP_UNARY + (int)op, (pgpu_buffer *[]){x, out}, 2,
                       (uint32_t[]){(uint32_t)x->length, bits(a), bits(b)}, 3, x->length, 256), out);
}
pgpu_buffer *pgpu_axpy(float a, pgpu_buffer *x, pgpu_buffer *y) {
  if (!pair(x, y, "axpy") || !same_length(x, y, "axpy")) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(x->res.dev, PGPU_F32, x->length);
  if (!out) return NULL;
  return done(run_flat(x->res.dev, OP_AXPY, (pgpu_buffer *[]){x, y, out}, 3,
                       (uint32_t[]){(uint32_t)x->length, bits(a)}, 2, x->length, 256), out);
}
pgpu_buffer *pgpu_range(pgpu_device *d, uint64_t n, float start, float step) {
  pgpu_buffer *out = pgpu_buffer_new(d, PGPU_F32, n);
  if (!out) return NULL;
  return done(run_flat(d, OP_RANGE, &out, 1, (uint32_t[]){(uint32_t)n, bits(start), bits(step)}, 3,
                       n, 256), out);
}
pgpu_buffer *pgpu_random(pgpu_device *d, uint64_t n, uint32_t seed) {
  pgpu_buffer *out = pgpu_buffer_new(d, PGPU_F32, n);
  if (!out) return NULL;
  return done(run_flat(d, OP_RANDOM, &out, 1, (uint32_t[]){(uint32_t)n, seed}, 2, n, 256), out);
}

/* ---- reductions ---------------------------------------------------------- */
#define FOLD 4096u /* elements per workgroup in reduce.wgsl and arg.wgsl */

pgpu_buffer *pgpu_reduce(pgpu_reduce_op op, pgpu_buffer *x, pgpu_buffer *y) {
  pgpu_device *d = x->res.dev;
  const char *name = reduce_names[op];
  if (!is(x, PGPU_F32, name)) return NULL;
  if (op == PGPU_DOT && (!pair(x, y, name) || !same_length(x, y, name))) return NULL;
  bool cpu = pgpu_is_cpu(d);  /* folds everything in one pass */
  pgpu_buffer *in = x;
  int run_op = OP_REDUCE + (int)op;
  for (;;) {
    uint32_t n = (uint32_t)in->length;
    pgpu_buffer *out = pgpu_buffer_new(d, PGPU_F32, cpu ? 1 : ceil_div(n, FOLD));
    bool ok = out && run_flat(d, run_op, (pgpu_buffer *[]){in, out, y},
                              run_op == OP_REDUCE + PGPU_DOT ? 3 : 2, &n, 1, n, FOLD);
    if (in != x) pgpu_buffer_free(in);
    if (!ok) { pgpu_buffer_free(out); return NULL; }
    if (out->length == 1) return out;
    in = out;
    if (op == PGPU_DOT) run_op = OP_REDUCE + PGPU_SUM;
  }
}

pgpu_buffer *pgpu_arg(bool largest, pgpu_buffer *x) {
  pgpu_device *d = x->res.dev;
  if (!is(x, PGPU_F32, largest ? "argmax" : "argmin")) return NULL;
  bool cpu = pgpu_is_cpu(d);
  pgpu_buffer *in = x;
  uint32_t params[2] = {(uint32_t)x->length, 1};
  for (;;) {
    uint32_t left = cpu ? 1 : ceil_div(params[0], FOLD);
    pgpu_buffer *out = pgpu_buffer_new(d, PGPU_U32, 2 * (uint64_t)left);
    bool ok = out && run_flat(d, largest ? OP_ARGMAX : OP_ARGMIN, (pgpu_buffer *[]){in, out}, 2,
                              params, 2, params[0], FOLD);
    if (in != x) pgpu_buffer_free(in);
    if (!ok) { pgpu_buffer_free(out); return NULL; }
    if (left == 1) return out;
    in = out;
    params[0] = left;
    params[1] = 0;
  }
}

/* ---- matrices ------------------------------------------------------------ */
uint64_t pgpu_matmul_budget = 1ull << 31;

/* Rows (a multiple of tile) whose work fits the budget of one submission. */
static uint32_t rows_at_once(const pgpu_device *d, uint32_t rows, uint64_t work_per_row,
                             uint32_t tile) {
  if (pgpu_is_cpu(d)) return rows;
  uint64_t n = pgpu_matmul_budget / work_per_row / tile * tile;
  if (n < tile) n = tile;
  uint64_t limit = (uint64_t)d->info.max_workgroups * tile;
  if (n > limit) n = limit;
  return n < rows ? (uint32_t)n : rows;
}

pgpu_buffer *pgpu_matmul(pgpu_buffer *a, pgpu_buffer *b, uint32_t rows, uint32_t inner,
                         uint32_t cols) {
  pgpu_device *d = a->res.dev;
  if (!pair(a, b, "matmul") || !shape(a, rows, inner, "matmul, left side") ||
      !shape(b, inner, cols, "matmul, right side")) return NULL;
  if (ceil_div(cols, 16) > d->info.max_workgroups) {
    pgpu_fail("gpu.value", "matmul: %u columns are too many for '%s'", cols, d->info.name);
    return NULL;
  }
  pgpu_buffer *out = pgpu_buffer_new(d, PGPU_F32, (uint64_t)rows * cols);
  if (!out) return NULL;
  uint32_t step = rows_at_once(d, rows, (uint64_t)inner * cols, 16);
  bool ok = true;
  for (uint32_t row = 0; ok && row < rows; row += step) {
    uint32_t count = rows - row < step ? rows - row : step;
    ok = run(d, OP_MATMUL, (pgpu_buffer *[]){a, b, out}, 3, (uint32_t[]){rows, inner, cols, row}, 4,
             ceil_div(cols, 16), ceil_div(count, 16));
    if (step < rows) ok = ok && pgpu_flush(d);
    if (rows - row <= step) break;  /* row += step could wrap */
  }
  return done(ok, out);
}
pgpu_buffer *pgpu_transpose(pgpu_buffer *a, uint32_t rows, uint32_t cols) {
  if (!is(a, PGPU_F32, "transpose") || !shape(a, rows, cols, "transpose")) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(a->res.dev, PGPU_F32, a->length);
  if (!out) return NULL;
  return done(run_flat(a->res.dev, OP_TRANSPOSE, (pgpu_buffer *[]){a, out}, 2,
                       (uint32_t[]){rows, cols}, 2, a->length, 256), out);
}
pgpu_buffer *pgpu_add_row(pgpu_buffer *a, pgpu_buffer *row, uint32_t rows, uint32_t cols) {
  if (!pair(a, row, "add_row") || !shape(a, rows, cols, "add_row") ||
      !shape(row, 1, cols, "add_row, the row")) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(a->res.dev, PGPU_F32, a->length);
  if (!out) return NULL;
  return done(run_flat(a->res.dev, OP_ADD_ROW, (pgpu_buffer *[]){a, row, out}, 3,
                       (uint32_t[]){(uint32_t)a->length, cols}, 2, a->length, 256), out);
}
pgpu_buffer *pgpu_row_norms(pgpu_buffer *a, uint32_t rows, uint32_t cols) {
  if (!is(a, PGPU_F32, "row_norms") || !shape(a, rows, cols, "row_norms")) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(a->res.dev, PGPU_F32, rows);
  if (!out) return NULL;
  return done(run_flat(a->res.dev, OP_ROW_NORMS, (pgpu_buffer *[]){a, out}, 2,
                       (uint32_t[]){rows, cols}, 2, rows, 64), out);
}

/* ---- images -------------------------------------------------------------- */
#define MAX_SIDE 16384u
static bool image(const pgpu_buffer *img, uint32_t w, uint32_t h, const char *what) {
  if (!is(img, PGPU_U32, what)) return false;
  if (w > MAX_SIDE || h > MAX_SIDE)
    return pgpu_fail("gpu.value", "%s: %u x %u is larger than %u x %u", what, w, h, MAX_SIDE,
                     MAX_SIDE);
  return shape(img, w, h, what);
}

pgpu_buffer *pgpu_pixels(pgpu_pixel_op op, pgpu_buffer *img, float a, float b) {
  if (!is(img, PGPU_U32, pixel_names[op])) return NULL;
  if (op == PGPU_THRESHOLD && !(a >= 0 && a <= 255)) {
    pgpu_fail("gpu.value", "threshold %g is outside 0..255", (double)a);
    return NULL;
  }
  if (!isfinite(a) || !isfinite(b)) {
    pgpu_fail("gpu.value", "%s needs finite numbers", pixel_names[op]);
    return NULL;
  }
  pgpu_buffer *out = pgpu_buffer_new(img->res.dev, PGPU_U32, img->length);
  if (!out) return NULL;
  return done(run_flat(img->res.dev, OP_PIXELS + (int)op, (pgpu_buffer *[]){img, out}, 2,
                       (uint32_t[]){(uint32_t)img->length, bits(a), bits(b)}, 3, img->length, 256),
              out);
}
pgpu_buffer *pgpu_convolve(pgpu_buffer *img, uint32_t w, uint32_t h, pgpu_buffer *weights,
                           uint32_t kw, uint32_t kh, float bias) {
  pgpu_device *d = img->res.dev;
  if (!image(img, w, h, "convolve") || !is(weights, PGPU_F32, "convolve, the weights") ||
      !shape(weights, kh, kw, "convolve, the weights")) return NULL;
  if (weights->res.dev != d) {
    pgpu_fail("gpu.value", "convolve: the weights belong to another device");
    return NULL;
  }
  if (kw % 2 == 0 || kh % 2 == 0 || kw > 255 || kh > 255) {
    pgpu_fail("gpu.value", "convolve: a %u x %u filter; sides must be odd and at most 255", kw, kh);
    return NULL;
  }
  pgpu_buffer *out = pgpu_buffer_new(d, PGPU_U32, img->length);
  if (!out) return NULL;
  uint32_t step = rows_at_once(d, h, (uint64_t)w * kw * kh, 8);
  bool ok = true;
  for (uint32_t row = 0; ok && row < h; row += step) {
    uint32_t count = h - row < step ? h - row : step;
    ok = run(d, OP_CONVOLVE, (pgpu_buffer *[]){img, weights, out}, 3,
             (uint32_t[]){w, h, kw, kh, bits(bias), row}, 6, ceil_div(w, 8), ceil_div(count, 8));
    if (step < h) ok = ok && pgpu_flush(d);
  }
  return done(ok, out);
}
pgpu_buffer *pgpu_sobel(pgpu_buffer *img, uint32_t w, uint32_t h) {
  if (!image(img, w, h, "sobel")) return NULL;
  pgpu_buffer *out = pgpu_buffer_new(img->res.dev, PGPU_U32, img->length);
  if (!out) return NULL;
  return done(run(img->res.dev, OP_SOBEL, (pgpu_buffer *[]){img, out}, 2, (uint32_t[]){w, h}, 2,
                  ceil_div(w, 8), ceil_div(h, 8)), out);
}
pgpu_buffer *pgpu_resize(pgpu_buffer *img, uint32_t w, uint32_t h, uint32_t to_w, uint32_t to_h,
                         bool smooth) {
  if (!image(img, w, h, "resize")) return NULL;
  if (to_w < 1 || to_h < 1 || to_w > MAX_SIDE || to_h > MAX_SIDE) {
    pgpu_fail("gpu.value", "resize: %u x %u is outside 1..%u", to_w, to_h, MAX_SIDE);
    return NULL;
  }
  pgpu_buffer *out = pgpu_buffer_new(img->res.dev, PGPU_U32, (uint64_t)to_w * to_h);
  if (!out) return NULL;
  return done(run(img->res.dev, OP_RESIZE, (pgpu_buffer *[]){img, out}, 2,
                  (uint32_t[]){w, h, to_w, to_h, smooth}, 5, ceil_div(to_w, 8), ceil_div(to_h, 8)),
              out);
}
