/* Devices, object ownership, bounds checks and the profiler. */
#define _GNU_SOURCE /* clock_gettime */
#include "pgpu_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- errors ------------------------------------------------------------- */
static char error_kind[24], error_text[2048];
bool pgpu_fail(const char *kind, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  snprintf(error_kind, sizeof error_kind, "%s", kind);
  vsnprintf(error_text, sizeof error_text, fmt, ap);
  va_end(ap);
  return false;
}
const char *pgpu_error_kind(void) { return error_kind; }
const char *pgpu_error_text(void) { return error_text; }

double pgpu_now_ms(void) {
  struct timespec t;
#ifdef CLOCK_MONOTONIC
  clock_gettime(CLOCK_MONOTONIC, &t);
#else
  timespec_get(&t, TIME_UTC);
#endif
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

/* ---- discovery ---------------------------------------------------------- */
const char *pgpu_kind_name(pgpu_kind kind) {
  static const char *const names[] = {"discrete", "integrated", "virtual", "unknown",
                                      "cpu", "software"};
  return names[kind];
}
const char *pgpu_dtype_name(pgpu_dtype t) {
  static const char *const names[] = {"f32", "i32", "u32"};
  return names[t];
}
bool pgpu_is_hardware(const pgpu_info *info) {
  return info->kind <= PGPU_KIND_UNKNOWN;
}

/* Keep this in step with the table in docs/HARDWARE.md. A row may say more
 * than "experimental" only if the test suite runs on it. */
const char *pgpu_evidence(const pgpu_info *info) {
  if (info->kind == PGPU_KIND_CPU) return "reference";
  if (info->kind == PGPU_KIND_SOFTWARE &&
      (!strcmp(info->api, "vulkan") || !strcmp(info->api, "d3d12")))
    return "software-tested";
  if (info->kind == PGPU_KIND_VIRTUAL && !strcmp(info->api, "metal")) return "virtual-tested";
  return "experimental";
}

static pgpu_info devices[PGPU_MAX_DEVICES];
static int ndevices;

int pgpu_devices(const pgpu_info **list) {
  /* Discovery talks to every driver, so it runs once per process. */
  if (ndevices == 0) {
    int n = pgpu_webgpu_discover(devices, 0);
    pgpu_info *cpu = &devices[n];
    memset(cpu, 0, sizeof *cpu);
    snprintf(cpu->name, sizeof cpu->name, "POORIA CPU reference");
    snprintf(cpu->vendor, sizeof cpu->vendor, "POORIA");
    snprintf(cpu->driver, sizeof cpu->driver, "single-threaded C, version %s", PGPU_VERSION);
    snprintf(cpu->api, sizeof cpu->api, "cpu");
    cpu->kind = PGPU_KIND_CPU;
    cpu->max_buffer_bytes = SIZE_MAX > UINT32_MAX ? (1ull << 34) - 4 : INT32_MAX - 3;
    cpu->max_kernel_buffers = PGPU_MAX_BINDINGS - 1;
    cpu->max_workgroups = 65535;
    cpu->max_workgroup_size = 256;
    ndevices = n + 1;
  }
  if (list) *list = devices;
  return ndevices;
}

static int best(const pgpu_info *list, int n, int kind /* -1: any hardware */) {
  int found = -1;
  for (int i = 0; i < n; i++) {
    if (kind >= 0 ? (int)list[i].kind != kind : !pgpu_is_hardware(&list[i])) continue;
    if (found < 0 || list[i].kind < list[found].kind) found = i;
  }
  return found;
}

int pgpu_choose(const char *choice) {
  const pgpu_info *list;
  int n = pgpu_devices(&list);
  if (!strcmp(choice, "auto")) {
    const char *forced = getenv("POORIA_GPU_DEVICE");
    if (forced && *forced && strcmp(forced, "auto") != 0) return pgpu_choose(forced);
    int i = best(list, n, -1);
    return i >= 0 ? i : n - 1;
  }
  if (!strcmp(choice, "cpu")) return n - 1;
  int i;
  if (!strcmp(choice, "gpu")) i = best(list, n, -1);
  else if (!strcmp(choice, "discrete")) i = best(list, n, PGPU_KIND_DISCRETE);
  else if (!strcmp(choice, "integrated")) i = best(list, n, PGPU_KIND_INTEGRATED);
  else if (!strcmp(choice, "software")) i = best(list, n, PGPU_KIND_SOFTWARE);
  else {
    pgpu_fail("gpu.value", "unknown device choice '%s' (auto, gpu, discrete, integrated, "
              "software or cpu)", choice);
    return -1;
  }
  if (i < 0) {
    const char *why = pgpu_webgpu_problem();
    pgpu_fail("gpu.device", "no %s device found%s%s", choice, *why ? ": " : "", why);
  }
  return i;
}

/* ---- devices ------------------------------------------------------------ */
pgpu_device *pgpu_open(int index) {
  const pgpu_info *list;
  int n = pgpu_devices(&list);
  if (index < 0 || index >= n) {
    pgpu_fail("gpu.value", "device index %d is outside 0..%d", index, n - 1);
    return NULL;
  }
  pgpu_device *d = calloc(1, sizeof *d);
  if (!d) { pgpu_fail("gpu.memory", "out of memory"); return NULL; }
  d->info = list[index];
  d->adapter = index;
  d->be = list[index].kind == PGPU_KIND_CPU ? &pgpu_cpu_backend : &pgpu_webgpu_backend;
  if (!d->be->open(d)) { free(d); return NULL; }
  return d;
}

static void *res_new(pgpu_device *d, pgpu_res_type type, size_t size) {
  pgpu_res *r = calloc(1, size);
  if (!r) { pgpu_fail("gpu.memory", "out of memory"); return NULL; }
  r->dev = d;
  r->type = type;
  r->next = d->resources;
  if (r->next) r->next->prev = r;
  d->resources = r;
  return r;
}
static void res_free(pgpu_res *r) {
  if (r->prev) r->prev->next = r->next;
  else r->dev->resources = r->next;
  if (r->next) r->next->prev = r->prev;
  free(r);
}

void pgpu_close(pgpu_device *d) {
  if (!d) return;
  d->be->finish(d);
  while (d->resources) {
    pgpu_res *r = d->resources;
    switch (r->type) {
      case RES_BUFFER: pgpu_buffer_free((pgpu_buffer *)r); break;
      case RES_KERNEL: pgpu_kernel_free((pgpu_kernel *)r); break;
      case RES_FENCE: pgpu_fence_free((pgpu_fence *)r); break;
      case RES_READBACK: pgpu_read_free((pgpu_readback *)r); break;
    }
  }
  d->be->close(d);
  free(d);
}

const pgpu_info *pgpu_device_info(const pgpu_device *d) { return &d->info; }
const pgpu_stats *pgpu_device_stats(const pgpu_device *d) { return &d->stats; }
bool pgpu_is_cpu(const pgpu_device *d) { return d->be == &pgpu_cpu_backend; }
bool pgpu_flush(pgpu_device *d) { return d->be->flush(d); }
bool pgpu_finish(pgpu_device *d) { return d->be->finish(d); }

/* ---- buffers ------------------------------------------------------------ */
pgpu_buffer *pgpu_buffer_new(pgpu_device *d, pgpu_dtype t, uint64_t length) {
  if (length == 0) {
    pgpu_fail("gpu.value", "a buffer needs at least one element");
    return NULL;
  }
  if (length > d->info.max_buffer_bytes / 4) {
    pgpu_fail("gpu.memory", "%llu elements need %.0f MiB, but one buffer of '%s' holds at most "
              "%.0f MiB", (unsigned long long)length, (double)length * 4 / 1048576.0,
              d->info.name, (double)d->info.max_buffer_bytes / 1048576.0);
    return NULL;
  }
  pgpu_buffer *b = res_new(d, RES_BUFFER, sizeof *b);
  if (!b) return NULL;
  b->dtype = t;
  b->length = length;
  if (!d->be->buffer_new(b)) { res_free(&b->res); return NULL; }
  d->stats.buffers++;
  d->stats.bytes += length * 4;
  if (d->stats.bytes > d->stats.peak_bytes) d->stats.peak_bytes = d->stats.bytes;
  return b;
}
void pgpu_buffer_free(pgpu_buffer *b) {
  if (!b) return;
  pgpu_device *d = b->res.dev;
  d->be->buffer_free(b);
  d->stats.buffers--;
  d->stats.bytes -= b->length * 4;
  res_free(&b->res);
}
pgpu_device *pgpu_buffer_device(const pgpu_buffer *b) { return b->res.dev; }
pgpu_dtype pgpu_buffer_dtype(const pgpu_buffer *b) { return b->dtype; }
uint64_t pgpu_buffer_length(const pgpu_buffer *b) { return b->length; }

static bool in_range(const pgpu_buffer *b, uint64_t first, uint64_t count, const char *what) {
  if (count > 0 && first <= b->length && count <= b->length - first) return true;
  return pgpu_fail("gpu.value", "%s of %llu elements at %llu does not fit a buffer of %llu", what,
                   (unsigned long long)count, (unsigned long long)first,
                   (unsigned long long)b->length);
}

bool pgpu_write(pgpu_buffer *b, uint64_t first, const void *data, uint64_t count) {
  if (!in_range(b, first, count, "a write")) return false;
  b->res.dev->stats.uploaded += count * 4;
  return b->res.dev->be->write(b, first * 4, data, count * 4);
}
bool pgpu_copy(pgpu_buffer *to, uint64_t to_first, pgpu_buffer *from, uint64_t from_first,
               uint64_t count) {
  if (to->res.dev != from->res.dev)
    return pgpu_fail("gpu.value", "the buffers belong to different devices");
  if (to->dtype != from->dtype)
    return pgpu_fail("gpu.value", "cannot copy %s into %s", pgpu_dtype_name(from->dtype),
                     pgpu_dtype_name(to->dtype));
  if (to == from) return pgpu_fail("gpu.value", "cannot copy a buffer onto itself");
  if (!in_range(to, to_first, count, "a copy") || !in_range(from, from_first, count, "a copy"))
    return false;
  return to->res.dev->be->copy(to, to_first * 4, from, from_first * 4, count * 4);
}

pgpu_readback *pgpu_read_start(pgpu_buffer *b, uint64_t first, uint64_t count) {
  if (!in_range(b, first, count, "a read")) return NULL;
  pgpu_device *d = b->res.dev;
  pgpu_readback *r = res_new(d, RES_READBACK, sizeof *r);
  if (!r) return NULL;
  r->dtype = b->dtype;
  r->count = count;
  if (!d->be->read_start(r, b, first * 4)) { res_free(&r->res); return NULL; }
  d->stats.downloaded += count * 4;
  return r;
}
bool pgpu_read_ready(pgpu_readback *r) { return r->res.dev->be->read_ready(r); }
uint64_t pgpu_read_count(const pgpu_readback *r) { return r->count; }
pgpu_dtype pgpu_read_dtype(const pgpu_readback *r) { return r->dtype; }
bool pgpu_read_finish(pgpu_readback *r, void *data) {
  return r->res.dev->be->read_finish(r, data);
}
void pgpu_read_free(pgpu_readback *r) {
  if (!r) return;
  r->res.dev->be->read_free(r);
  res_free(&r->res);
}
bool pgpu_read(pgpu_buffer *b, uint64_t first, void *data, uint64_t count) {
  pgpu_readback *r = pgpu_read_start(b, first, count);
  if (!r) return false;
  bool ok = pgpu_read_finish(r, data);
  pgpu_read_free(r);
  return ok;
}

/* ---- fences ------------------------------------------------------------- */
pgpu_fence *pgpu_fence_new(pgpu_device *d) {
  pgpu_fence *f = res_new(d, RES_FENCE, sizeof *f);
  if (f && !d->be->fence_new(f)) { res_free(&f->res); return NULL; }
  return f;
}
bool pgpu_fence_done(pgpu_fence *f) {
  if (!f->done) f->done = f->res.dev->be->fence_done(f);
  return f->done;
}
bool pgpu_fence_wait(pgpu_fence *f) {
  if (!f->done) f->done = f->res.dev->be->fence_wait(f);
  return f->done;
}
void pgpu_fence_free(pgpu_fence *f) {
  if (!f) return;
  f->res.dev->be->fence_free(f);
  res_free(&f->res);
}

/* ---- kernels ------------------------------------------------------------ */
pgpu_kernel *pgpu_kernel_new(pgpu_device *d, const char *name, const char *wgsl,
                             const char *entry) {
  pgpu_kernel *k = res_new(d, RES_KERNEL, sizeof *k);
  if (!k) return NULL;
  snprintf(k->name, sizeof k->name, "%s", name);
  if (!d->be->kernel_new(k, wgsl, entry)) { res_free(&k->res); return NULL; }
  d->stats.kernels++;
  return k;
}
void pgpu_kernel_free(pgpu_kernel *k) {
  if (!k) return;
  k->res.dev->be->kernel_free(k);
  k->res.dev->stats.kernels--;
  res_free(&k->res);
}
bool pgpu_kernel_run(pgpu_kernel *k, pgpu_buffer *const *buffers, int nbuffers,
                     const uint32_t *params, int nparams, const uint32_t groups[3]) {
  const pgpu_info *info = &k->res.dev->info;
  if (nbuffers < 1 || nbuffers > (int)info->max_kernel_buffers || nbuffers >= PGPU_MAX_BINDINGS)
    return pgpu_fail("gpu.kernel", "kernel '%s' got %d buffers; '%s' allows 1 to %d", k->name,
                     nbuffers, info->name, (int)info->max_kernel_buffers < PGPU_MAX_BINDINGS
                       ? (int)info->max_kernel_buffers : PGPU_MAX_BINDINGS - 1);
  if (nparams > PGPU_MAX_PARAMS)
    return pgpu_fail("gpu.kernel", "kernel '%s' got %d parameters; the limit is %d", k->name,
                     nparams, PGPU_MAX_PARAMS);
  for (int i = 0; i < 3; i++)
    if (groups[i] < 1 || groups[i] > info->max_workgroups)
      return pgpu_fail("gpu.kernel", "kernel '%s': %u workgroups in dimension %d; '%s' allows "
                       "1 to %u", k->name, groups[i], i + 1, info->name, info->max_workgroups);
  for (int i = 0; i < nbuffers; i++) {
    if (buffers[i]->res.dev != k->res.dev)
      return pgpu_fail("gpu.value", "buffer %d belongs to another device than kernel '%s'", i,
                       k->name);
    for (int j = 0; j < i; j++)
      if (buffers[i] == buffers[j])
        return pgpu_fail("gpu.kernel", "kernel '%s': buffers %d and %d are the same buffer; "
                         "copy it first", k->name, j, i);
  }
  k->res.dev->stats.dispatches++;
  return k->res.dev->be->kernel_run(k, buffers, nbuffers, params, nparams, groups);
}

/* ---- profiler ----------------------------------------------------------- */
void pgpu_profile_add(pgpu_device *d, const char *name, double ms) {
  int i = 0;
  while (i < d->nrows && strcmp(d->rows[i].name, name) != 0) i++;
  if (i == PGPU_MAX_ROWS) { i--; name = "(others)"; }
  pgpu_profile_row *r = &d->rows[i];
  if (i == d->nrows) {
    memset(r, 0, sizeof *r);
    r->min_ms = ms;
    d->nrows++;
  }
  snprintf(r->name, sizeof r->name, "%s", name);
  r->calls++;
  r->total_ms += ms;
  if (ms < r->min_ms) r->min_ms = ms;
  if (ms > r->max_ms) r->max_ms = ms;
}
void pgpu_profile_start(pgpu_device *d) {
  d->be->profile_collect(d);
  d->nrows = 0;
  d->profiling = true;
}
void pgpu_profile_stop(pgpu_device *d) {
  d->be->profile_collect(d);
  d->profiling = false;
}
bool pgpu_profile_on_device(const pgpu_device *d) { return d->info.timestamps; }
static int slowest_first(const void *a, const void *b) {
  double x = ((const pgpu_profile_row *)a)->total_ms, y = ((const pgpu_profile_row *)b)->total_ms;
  return (x < y) - (x > y);
}
int pgpu_profile_rows(pgpu_device *d, const pgpu_profile_row **rows) {
  d->be->profile_collect(d);
  qsort(d->rows, (size_t)d->nrows, sizeof d->rows[0], slowest_first);
  *rows = d->rows;
  return d->nrows;
}
