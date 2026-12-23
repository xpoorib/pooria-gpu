#ifndef PGPU_INTERNAL_H
#define PGPU_INTERNAL_H
#include "pgpu.h"

/* ---- built-in operations as programs ----------------------------------- */
enum { OP_BINARY = 0,
       OP_UNARY = OP_BINARY + PGPU_BINARY_COUNT,
       OP_REDUCE = OP_UNARY + PGPU_UNARY_COUNT,
       OP_PIXELS = OP_REDUCE + PGPU_REDUCE_COUNT,
       OP_ARGMIN = OP_PIXELS + PGPU_PIXEL_COUNT,
       OP_ARGMAX, OP_AXPY, OP_RANGE, OP_RANDOM, OP_MATMUL, OP_TRANSPOSE,
       OP_ADD_ROW, OP_ROW_NORMS, OP_CONVOLVE, OP_SOBEL, OP_RESIZE, OP_COUNT };

typedef void (*pgpu_cpu_fn)(void *const *buffers, const uint32_t *params);
/* The two halves of an operation. wgsl is the complete source, valid until the
 * next call. */
const char *pgpu_op_wgsl(int op);
pgpu_cpu_fn pgpu_op_cpu(int op);
const char *pgpu_op_name(int op);

/* ---- objects ------------------------------------------------------------ */
typedef enum { RES_BUFFER, RES_KERNEL, RES_FENCE, RES_READBACK } pgpu_res_type;
/* Everything a device owns starts with this, linked so that closing the device
 * can free it. */
typedef struct pgpu_res {
  pgpu_device *dev;
  struct pgpu_res *prev, *next;
  pgpu_res_type type;
} pgpu_res;

struct pgpu_buffer {
  pgpu_res res;
  pgpu_dtype dtype;
  uint64_t length;
  void *mem;            /* host memory (cpu) or WGPUBuffer */
  uint64_t batch;       /* webgpu: last batch that uses it */
};
struct pgpu_readback {
  pgpu_res res;
  pgpu_dtype dtype;
  uint64_t count;
  void *mem;            /* host copy (cpu) or staging WGPUBuffer */
  int state;            /* 0 pending, 1 ready, -1 failed */
};
struct pgpu_fence {
  pgpu_res res;
  void *signal;
  bool done;
};
struct pgpu_kernel {
  pgpu_res res;
  char name[48];
  void *pipeline, *layout;
};

typedef struct {
  bool (*open)(pgpu_device *d);
  void (*close)(pgpu_device *d);
  bool (*buffer_new)(pgpu_buffer *b);
  void (*buffer_free)(pgpu_buffer *b);
  bool (*write)(pgpu_buffer *b, uint64_t at, const void *data, uint64_t bytes);
  bool (*copy)(pgpu_buffer *to, uint64_t to_at, pgpu_buffer *from, uint64_t from_at,
               uint64_t bytes);
  bool (*read_start)(pgpu_readback *r, pgpu_buffer *b, uint64_t at);
  bool (*read_ready)(pgpu_readback *r);
  bool (*read_finish)(pgpu_readback *r, void *data);
  void (*read_free)(pgpu_readback *r);
  bool (*fence_new)(pgpu_fence *f);
  bool (*fence_done)(pgpu_fence *f);
  bool (*fence_wait)(pgpu_fence *f);
  void (*fence_free)(pgpu_fence *f);
  bool (*kernel_new)(pgpu_kernel *k, const char *wgsl, const char *entry);
  void (*kernel_free)(pgpu_kernel *k);
  bool (*kernel_run)(pgpu_kernel *k, pgpu_buffer *const *buffers, int nbuffers,
                     const uint32_t *params, int nparams, const uint32_t groups[3]);
  bool (*op_run)(pgpu_device *d, int op, pgpu_buffer *const *buffers, int nbuffers,
                 const uint32_t *params, int nparams, const uint32_t groups[3]);
  bool (*flush)(pgpu_device *d);
  bool (*finish)(pgpu_device *d);
  void (*profile_collect)(pgpu_device *d);
} pgpu_backend;
extern const pgpu_backend pgpu_cpu_backend, pgpu_webgpu_backend;

#define PGPU_MAX_ROWS 96
struct pgpu_device {
  const pgpu_backend *be;
  pgpu_info info;
  int adapter;          /* webgpu: index of the adapter */
  pgpu_stats stats;
  pgpu_res *resources;
  void *impl;
  bool profiling;
  pgpu_profile_row rows[PGPU_MAX_ROWS];
  int nrows;
};
void pgpu_profile_add(pgpu_device *d, const char *name, double ms);

/* WebGPU discovery: appends to list, returns the new count. Leaves the reason
 * in pgpu_webgpu_problem() when there is nothing to append. */
#define PGPU_MAX_DEVICES 24
int pgpu_webgpu_discover(pgpu_info *list, int n);

#endif
