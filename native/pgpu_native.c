/* POORIA binding: checks argument types, turns lists into 32-bit arrays and
 * back, and hands out generation-checked Int handles. Everything else is in
 * the core. */
#include "pgpu_native.h"
#include "pgpu.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- arguments ------------------------------------------------------------ */
/* The first problem wins; later calls return zeros, so a native can fetch all
 * its arguments and then check vm->has_error once. */
static Value failed(VM *vm) {
  if (!vm->has_error) vm_raise_msg(vm, pgpu_error_kind(), "%s", pgpu_error_text());
  return val_nil();
}
static int64_t int_at(VM *vm, Value *a, int i) {
  if (a[i].tag == VAL_INT) return a[i].i;
  if (!vm->has_error)
    vm_raise_msg(vm, "type", "argument %d must be an Int, got %s", i + 1, vm_type_name(vm, a[i]));
  return 0;
}
static uint64_t count_at(VM *vm, Value *a, int i) {
  int64_t v = int_at(vm, a, i);
  if (v < 0 && !vm->has_error)
    vm_raise_msg(vm, "gpu.value", "argument %d must not be negative (%lld)", i + 1, (long long)v);
  return v < 0 ? 0 : (uint64_t)v;
}
static uint32_t u32_at(VM *vm, Value *a, int i) {
  uint64_t v = count_at(vm, a, i);
  if (v > UINT32_MAX && !vm->has_error)
    vm_raise_msg(vm, "gpu.value", "argument %d is too large (%llu)", i + 1, (unsigned long long)v);
  return (uint32_t)v;
}
static float num_at(VM *vm, Value *a, int i) {
  if (a[i].tag == VAL_NUM) return (float)a[i].n;
  if (a[i].tag == VAL_INT) return (float)a[i].i;
  if (!vm->has_error)
    vm_raise_msg(vm, "type", "argument %d must be a Num, got %s", i + 1, vm_type_name(vm, a[i]));
  return 0;
}
static bool bool_at(VM *vm, Value *a, int i) {
  if (a[i].tag == VAL_BOOL) return a[i].b;
  if (!vm->has_error)
    vm_raise_msg(vm, "type", "argument %d must be a Bool, got %s", i + 1, vm_type_name(vm, a[i]));
  return false;
}
static const char *text_at(VM *vm, Value *a, int i) {
  if (is_obj(a[i], OBJ_STR)) return ((Str *)a[i].o)->bytes;
  if (!vm->has_error)
    vm_raise_msg(vm, "type", "argument %d must be a Text, got %s", i + 1, vm_type_name(vm, a[i]));
  return "";
}
static List *list_at(VM *vm, Value *a, int i) {
  if (is_obj(a[i], OBJ_LIST)) return (List *)a[i].o;
  if (!vm->has_error)
    vm_raise_msg(vm, "type", "argument %d must be a List, got %s", i + 1, vm_type_name(vm, a[i]));
  return NULL;
}
/* An operation's number from its name. */
static int op_at(VM *vm, Value *a, int i, const char *(*name)(int), int n, const char *what) {
  const char *want = text_at(vm, a, i);
  for (int op = 0; op < n; op++)
    if (!strcmp(name(op), want)) return op;
  if (!vm->has_error) vm_raise_msg(vm, "gpu.value", "unknown %s operation '%s'", what, want);
  return 0;
}

/* ---- handles --------------------------------------------------------------- */
typedef enum { H_NONE, H_DEVICE, H_BUFFER, H_KERNEL, H_FENCE, H_READ } HandleType;
static const char *const handle_names[] = {"", "device", "buffer", "kernel", "fence", "read"};
#define SLOT_BITS 24
typedef struct {
  void *item;
  pgpu_device *dev;
  uint32_t gen;
  int next_free;       /* index + 1 */
  int scope;           /* buffers: the scope that will free it, 0 = none */
  HandleType type;
} Slot;
static Slot *slots;
static int nslots, first_free, depth;

static int64_t handle_new(HandleType type, void *item, pgpu_device *dev) {
  int s = first_free - 1;
  if (s < 0) {
    if (nslots == (1 << SLOT_BITS) - 1) {
      pgpu_fail("gpu.memory", "more than %d live GPU handles", nslots);
      return 0;
    }
    if (nslots % 256 == 0) {
      Slot *grown = realloc(slots, (size_t)(nslots + 256) * sizeof *slots);
      if (!grown) { pgpu_fail("gpu.memory", "out of memory"); return 0; }
      slots = grown;
    }
    s = nslots++;
    slots[s].gen = 0;
  } else {
    first_free = slots[s].next_free;
  }
  slots[s] = (Slot){.item = item, .dev = dev, .gen = (slots[s].gen + 1) & 0x7fffffff,
                    .scope = type == H_BUFFER ? depth : 0, .type = type};
  return (int64_t)slots[s].gen << SLOT_BITS | (s + 1);
}
static Slot *slot_of(int64_t id, HandleType type) {
  int64_t s = (id & ((1 << SLOT_BITS) - 1)) - 1;
  if (id <= 0 || s < 0 || s >= nslots) return NULL;
  return slots[s].type == type && slots[s].gen == id >> SLOT_BITS ? &slots[s] : NULL;
}
static void slot_clear(Slot *s) {
  s->type = H_NONE;
  s->item = NULL;
  s->next_free = first_free;
  first_free = (int)(s - slots) + 1;
}
static void *handle_at(VM *vm, Value *a, int i, HandleType type) {
  int64_t id = int_at(vm, a, i);
  Slot *s = slot_of(id, type);
  if (s) return s->item;
  if (!vm->has_error)
    vm_raise_msg(vm, "handle", "this %s was already freed, or its device was closed",
                 handle_names[type]);
  return NULL;
}
#define DEVICE(i) ((pgpu_device *)handle_at(vm, a, i, H_DEVICE))
#define BUFFER(i) ((pgpu_buffer *)handle_at(vm, a, i, H_BUFFER))

static Value give(VM *vm, HandleType type, void *item, pgpu_device *dev) {
  if (!item) return failed(vm);
  int64_t id = handle_new(type, item, dev);
  if (id) return val_int(id);
  switch (type) {
    case H_BUFFER: pgpu_buffer_free(item); break;
    case H_KERNEL: pgpu_kernel_free(item); break;
    case H_FENCE: pgpu_fence_free(item); break;
    case H_READ: pgpu_read_free(item); break;
    default: pgpu_close(item);
  }
  return failed(vm);
}
static Value give_buffer(VM *vm, pgpu_buffer *b) {
  return give(vm, H_BUFFER, b, b ? pgpu_buffer_device(b) : NULL);
}
static Value nothing(VM *vm, bool ok) { return ok ? val_nil() : failed(vm); }

/* Freeing twice is allowed, so that clean-up code can be simple. */
#define FREE_NATIVE(name, type, free_it) \
  NATIVE(name) { \
    (void)argc; \
    Slot *s = slot_of(int_at(vm, a, 0), type); \
    if (vm->has_error || !s) return val_nil(); \
    free_it(s->item); \
    slot_clear(s); \
    return val_nil(); \
  }
#define NATIVE(name) static Value name(VM *vm, Value *a, int argc)
#define UNUSED (void)argc; (void)a; (void)vm

/* ---- lists ------------------------------------------------------------------ */
/* The runtime does not count list items as collected memory, so a loop that
 * reads big buffers would pile up dead lists. This collects now and then. */
static List *list_of(VM *vm, uint64_t n) {
  static uint64_t since;
  if (n > INT32_MAX) {
    vm_raise_msg(vm, "gpu.value", "a List holds at most %d elements; read the buffer in parts",
                 INT32_MAX);
    return NULL;
  }
  since += n * sizeof(Value);
  if (since > 64u << 20) {
    gc_collect(vm);
    since = n * sizeof(Value);
  }
  return list_new(vm, (int)n);
}

static uint32_t *words_from(VM *vm, List *l, pgpu_dtype t) {
  uint32_t *out = malloc((size_t)(l->len ? l->len : 1) * 4);
  if (!out) { pgpu_fail("gpu.memory", "out of memory"); failed(vm); return NULL; }
  for (int i = 0; i < l->len; i++) {
    Value v = l->items[i];
    if (t == PGPU_F32) {
      float f;
      if (v.tag == VAL_NUM) f = (float)v.n;
      else if (v.tag == VAL_INT) f = (float)v.i;
      else goto bad;
      memcpy(&out[i], &f, 4);
    } else {
      int64_t low = t == PGPU_I32 ? INT32_MIN : 0, high = t == PGPU_I32 ? INT32_MAX : UINT32_MAX;
      if (v.tag != VAL_INT) goto bad;
      if (v.i < low || v.i > high) {
        vm_raise_msg(vm, "gpu.value", "element %d (%lld) does not fit %s", i, (long long)v.i,
                     pgpu_dtype_name(t));
        free(out);
        return NULL;
      }
      out[i] = (uint32_t)v.i;
    }
    continue;
  bad:
    vm_raise_msg(vm, "type", "element %d must be %s for a %s buffer, got %s", i,
                 t == PGPU_F32 ? "a Num" : "an Int", pgpu_dtype_name(t), vm_type_name(vm, v));
    free(out);
    return NULL;
  }
  return out;
}
static Value list_from(VM *vm, const uint32_t *words, uint64_t n, pgpu_dtype t) {
  List *l = list_of(vm, n);
  if (!l) return val_nil();
  for (uint64_t i = 0; i < n; i++) {
    float f;
    if (t == PGPU_F32) {
      memcpy(&f, &words[i], 4);
      l->items[i] = val_num(f);
    } else {
      l->items[i] = val_int(t == PGPU_I32 ? (int64_t)(int32_t)words[i] : (int64_t)words[i]);
    }
  }
  l->len = (int)n;
  return val_obj(l);
}
static void put(VM *vm, Map *m, const char *key, Value v) {
  vm_push(vm, v);
  Value k = val_obj(str_new(vm, key, (int)strlen(key)));
  vm_push(vm, k);
  map_set(vm, m, k, v);
  vm_pop(vm);
  vm_pop(vm);
}
static void put_text(VM *vm, Map *m, const char *key, const char *text) {
  put(vm, m, key, val_obj(str_new(vm, text, (int)strlen(text))));
}

/* ---- devices ---------------------------------------------------------------- */
static Value info_map(VM *vm, const pgpu_info *info, int index) {
  Map *m = map_new(vm, 24);
  vm_push(vm, val_obj(m));
  put(vm, m, "index", val_int(index));
  put_text(vm, m, "name", info->name);
  put_text(vm, m, "vendor", info->vendor);
  put_text(vm, m, "driver", info->driver);
  put_text(vm, m, "api", info->api);
  put_text(vm, m, "kind", pgpu_kind_name(info->kind));
  put_text(vm, m, "evidence", pgpu_evidence(info));
  put(vm, m, "hardware", val_bool(pgpu_is_hardware(info)));
  put(vm, m, "vendor_id", val_int(info->vendor_id));
  put(vm, m, "device_id", val_int(info->device_id));
  put(vm, m, "max_buffer_bytes", val_int((int64_t)info->max_buffer_bytes));
  put(vm, m, "max_kernel_buffers", val_int(info->max_kernel_buffers));
  put(vm, m, "max_workgroups", val_int(info->max_workgroups));
  put(vm, m, "max_workgroup_size", val_int(info->max_workgroup_size));
  put(vm, m, "workgroup_memory", val_int(info->workgroup_memory));
  put(vm, m, "timestamps", val_bool(info->timestamps));
  put(vm, m, "float16", val_bool(info->float16));
  put(vm, m, "subgroups", val_bool(info->subgroups));
  vm_pop(vm);
  return val_obj(m);
}
NATIVE(n_devices) {
  UNUSED;
  const pgpu_info *list;
  int n = pgpu_devices(&list);
  List *l = list_new(vm, n);
  vm_push(vm, val_obj(l));
  for (int i = 0; i < n; i++) list_push_value(vm, l, info_map(vm, &list[i], i));
  vm_pop(vm);
  return val_obj(l);
}
NATIVE(n_problem) {
  UNUSED;
  pgpu_devices(NULL);
  const char *s = pgpu_webgpu_problem();
  return val_obj(str_new(vm, s, (int)strlen(s)));
}
NATIVE(n_library) {
  UNUSED;
  pgpu_devices(NULL);
  const char *s = pgpu_webgpu_library();
  return val_obj(str_new(vm, s, (int)strlen(s)));
}
static Value open_index(VM *vm, int index) {
  pgpu_device *d = index < 0 ? NULL : pgpu_open(index);
  return give(vm, H_DEVICE, d, d);
}
NATIVE(n_open) {
  UNUSED;
  const char *choice = text_at(vm, a, 0);
  return vm->has_error ? val_nil() : open_index(vm, pgpu_choose(choice));
}
NATIVE(n_open_index) {
  UNUSED;
  int64_t i = int_at(vm, a, 0);
  if (vm->has_error) return val_nil();
  return open_index(vm, i >= 0 && i < pgpu_devices(NULL) ? (int)i : 1 << 20);
}
NATIVE(n_close) {
  UNUSED;
  Slot *s = slot_of(int_at(vm, a, 0), H_DEVICE);
  if (vm->has_error || !s) return val_nil();
  pgpu_device *d = s->item;
  for (int i = 0; i < nslots; i++)
    if (slots[i].type != H_NONE && slots[i].dev == d) slot_clear(&slots[i]);
  pgpu_close(d);
  return val_nil();
}
NATIVE(n_info) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  if (!d) return val_nil();
  const pgpu_info *info = pgpu_device_info(d), *list;
  int n = pgpu_devices(&list), i = 0;
  while (i < n - 1 && (strcmp(list[i].name, info->name) || strcmp(list[i].api, info->api))) i++;
  return info_map(vm, info, i);
}
NATIVE(n_stats) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  if (!d) return val_nil();
  const pgpu_stats s = *pgpu_device_stats(d);
  Map *m = map_new(vm, 12);
  vm_push(vm, val_obj(m));
  put(vm, m, "bytes", val_int((int64_t)s.bytes));
  put(vm, m, "peak_bytes", val_int((int64_t)s.peak_bytes));
  put(vm, m, "uploaded", val_int((int64_t)s.uploaded));
  put(vm, m, "downloaded", val_int((int64_t)s.downloaded));
  put(vm, m, "buffers", val_int(s.buffers));
  put(vm, m, "kernels", val_int(s.kernels));
  put(vm, m, "dispatches", val_int(s.dispatches));
  put(vm, m, "submits", val_int(s.submits));
  vm_pop(vm);
  return val_obj(m);
}
NATIVE(n_flush) { UNUSED; pgpu_device *d = DEVICE(0); return d ? nothing(vm, pgpu_flush(d)) : val_nil(); }
NATIVE(n_finish) { UNUSED; pgpu_device *d = DEVICE(0); return d ? nothing(vm, pgpu_finish(d)) : val_nil(); }

/* ---- buffers ---------------------------------------------------------------- */
NATIVE(n_buffer_new) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  int t = op_at(vm, a, 1, (const char *(*)(int))pgpu_dtype_name, 3, "element type");
  uint64_t n = count_at(vm, a, 2);
  return vm->has_error ? val_nil() : give_buffer(vm, pgpu_buffer_new(d, (pgpu_dtype)t, n));
}
NATIVE(n_buffer_from) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  int t = op_at(vm, a, 1, (const char *(*)(int))pgpu_dtype_name, 3, "element type");
  List *l = list_at(vm, a, 2);
  uint32_t *words = vm->has_error ? NULL : words_from(vm, l, (pgpu_dtype)t);
  if (!words) return val_nil();
  pgpu_buffer *b = pgpu_buffer_new(d, (pgpu_dtype)t, (uint64_t)l->len);
  if (b && !pgpu_write(b, 0, words, (uint64_t)l->len)) { pgpu_buffer_free(b); b = NULL; }
  free(words);
  return give_buffer(vm, b);
}
FREE_NATIVE(n_buffer_free, H_BUFFER, pgpu_buffer_free)
NATIVE(n_write) {
  UNUSED;
  pgpu_buffer *b = BUFFER(0);
  uint64_t first = count_at(vm, a, 1);
  List *l = list_at(vm, a, 2);
  uint32_t *words = vm->has_error ? NULL : words_from(vm, l, pgpu_buffer_dtype(b));
  if (!words) return val_nil();
  bool ok = pgpu_write(b, first, words, (uint64_t)l->len);
  free(words);
  return nothing(vm, ok);
}
NATIVE(n_copy) {
  UNUSED;
  pgpu_buffer *to = BUFFER(0);
  uint64_t to_first = count_at(vm, a, 1);
  pgpu_buffer *from = BUFFER(2);
  uint64_t from_first = count_at(vm, a, 3), n = count_at(vm, a, 4);
  return vm->has_error ? val_nil() : nothing(vm, pgpu_copy(to, to_first, from, from_first, n));
}
/* nums: the caller declared List[Num], so an integer buffer is a mistake, and
 * the other way round. */
static bool read_type(VM *vm, pgpu_dtype t, bool nums) {
  if ((t == PGPU_F32) == nums) return true;
  vm_raise_msg(vm, "gpu.value", "this buffer holds %s; use %s", pgpu_dtype_name(t),
               nums ? "the *_ints function" : "the function for numbers");
  return false;
}
static Value take_read(VM *vm, pgpu_readback *r) {
  uint64_t n = pgpu_read_count(r);
  uint32_t *words = malloc((size_t)n * 4);
  Value out = val_nil();
  if (!words) pgpu_fail("gpu.memory", "out of memory");
  if (words && pgpu_read_finish(r, words)) out = list_from(vm, words, n, pgpu_read_dtype(r));
  else failed(vm);
  free(words);
  return out;
}
static Value read_list(VM *vm, Value *a, bool nums) {
  pgpu_buffer *b = BUFFER(0);
  uint64_t first = count_at(vm, a, 1), n = count_at(vm, a, 2);
  if (vm->has_error || !read_type(vm, pgpu_buffer_dtype(b), nums)) return val_nil();
  pgpu_readback *r = pgpu_read_start(b, first, n);
  if (!r) return failed(vm);
  Value out = take_read(vm, r);
  pgpu_read_free(r);
  return out;
}
NATIVE(n_read) { UNUSED; return read_list(vm, a, true); }
NATIVE(n_read_ints) { UNUSED; return read_list(vm, a, false); }
NATIVE(n_read_start) {
  UNUSED;
  pgpu_buffer *b = BUFFER(0);
  uint64_t first = count_at(vm, a, 1), n = count_at(vm, a, 2);
  if (vm->has_error) return val_nil();
  return give(vm, H_READ, pgpu_read_start(b, first, n), pgpu_buffer_device(b));
}
NATIVE(n_read_ready) {
  UNUSED;
  pgpu_readback *r = handle_at(vm, a, 0, H_READ);
  return r ? val_bool(pgpu_read_ready(r)) : val_nil();
}
static Value finish_read(VM *vm, Value *a, bool nums) {
  pgpu_readback *r = handle_at(vm, a, 0, H_READ);
  if (!r || !read_type(vm, pgpu_read_dtype(r), nums)) return val_nil();
  Value out = take_read(vm, r);
  pgpu_read_free(r);
  slot_clear(slot_of(a[0].i, H_READ));
  return out;
}
NATIVE(n_read_finish) { UNUSED; return finish_read(vm, a, true); }
NATIVE(n_read_finish_ints) { UNUSED; return finish_read(vm, a, false); }
FREE_NATIVE(n_read_free, H_READ, pgpu_read_free)

/* Scopes: buffers made between begin and end are freed at the end. */
NATIVE(n_scope_begin) { UNUSED; return val_int(++depth); }
NATIVE(n_scope_end) {
  UNUSED;
  int64_t level = int_at(vm, a, 0);
  if (vm->has_error || level < 1 || level > depth) return val_nil();
  for (int i = 0; i < nslots; i++)
    if (slots[i].type == H_BUFFER && slots[i].scope >= level) {
      pgpu_buffer_free(slots[i].item);
      slot_clear(&slots[i]);
    }
  depth = (int)level - 1;
  return val_nil();
}
NATIVE(n_keep) {  /* hand a buffer to the enclosing scope */
  UNUSED;
  if (!BUFFER(0)) return val_nil();
  Slot *s = slot_of(a[0].i, H_BUFFER);
  if (s->scope > 0 && s->scope == depth) s->scope--;
  return val_nil();
}

/* ---- synchronisation --------------------------------------------------------- */
NATIVE(n_fence) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  return d ? give(vm, H_FENCE, pgpu_fence_new(d), d) : val_nil();
}
NATIVE(n_fence_done) {
  UNUSED;
  pgpu_fence *f = handle_at(vm, a, 0, H_FENCE);
  return f ? val_bool(pgpu_fence_done(f)) : val_nil();
}
NATIVE(n_fence_wait) {
  UNUSED;
  pgpu_fence *f = handle_at(vm, a, 0, H_FENCE);
  return f ? nothing(vm, pgpu_fence_wait(f)) : val_nil();
}
FREE_NATIVE(n_fence_free, H_FENCE, pgpu_fence_free)

/* ---- operations --------------------------------------------------------------- */
#define RESULT(call) return vm->has_error ? val_nil() : give_buffer(vm, call)
NATIVE(n_binary) {
  UNUSED;
  int op = op_at(vm, a, 0, pgpu_binary_name, PGPU_BINARY_COUNT, "element-wise");
  pgpu_buffer *x = BUFFER(1), *y = BUFFER(2);
  RESULT(pgpu_binary((pgpu_binary_op)op, x, y));
}
NATIVE(n_unary) {
  UNUSED;
  int op = op_at(vm, a, 0, pgpu_unary_name, PGPU_UNARY_COUNT, "element-wise");
  pgpu_buffer *x = BUFFER(1);
  float p = num_at(vm, a, 2), q = num_at(vm, a, 3);
  RESULT(pgpu_unary((pgpu_unary_op)op, x, p, q));
}
NATIVE(n_axpy) {
  UNUSED;
  float k = num_at(vm, a, 0);
  pgpu_buffer *x = BUFFER(1), *y = BUFFER(2);
  RESULT(pgpu_axpy(k, x, y));
}
NATIVE(n_range) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  uint64_t n = count_at(vm, a, 1);
  float start = num_at(vm, a, 2), step = num_at(vm, a, 3);
  RESULT(pgpu_range(d, n, start, step));
}
NATIVE(n_random) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  uint64_t n = count_at(vm, a, 1);
  uint32_t seed = (uint32_t)int_at(vm, a, 2);
  RESULT(pgpu_random(d, n, seed));
}
NATIVE(n_reduce) {  /* op, x, y (0 unless dot) -> a one-element buffer */
  UNUSED;
  int op = op_at(vm, a, 0, pgpu_reduce_name, PGPU_REDUCE_COUNT, "reduction");
  pgpu_buffer *x = BUFFER(1), *y = op == PGPU_DOT ? BUFFER(2) : NULL;
  RESULT(pgpu_reduce((pgpu_reduce_op)op, x, y));
}
NATIVE(n_fold) {  /* the same, waiting for the number */
  UNUSED;
  int op = op_at(vm, a, 0, pgpu_reduce_name, PGPU_REDUCE_COUNT, "reduction");
  pgpu_buffer *x = BUFFER(1), *y = op == PGPU_DOT ? BUFFER(2) : NULL;
  if (vm->has_error) return val_nil();
  float r = 0;
  pgpu_buffer *out = pgpu_reduce((pgpu_reduce_op)op, x, y);
  bool ok = out && pgpu_read(out, 0, &r, 1);
  pgpu_buffer_free(out);
  return ok ? val_num(r) : failed(vm);
}
NATIVE(n_arg) {
  UNUSED;
  bool largest = bool_at(vm, a, 0);
  pgpu_buffer *x = BUFFER(1);
  if (vm->has_error) return val_nil();
  uint32_t r[2];
  pgpu_buffer *out = pgpu_arg(largest, x);
  bool ok = out && pgpu_read(out, 0, r, 2);
  pgpu_buffer_free(out);
  return ok ? val_int(r[0]) : failed(vm);
}
NATIVE(n_matmul) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0), *y = BUFFER(1);
  uint32_t rows = u32_at(vm, a, 2), inner = u32_at(vm, a, 3), cols = u32_at(vm, a, 4);
  RESULT(pgpu_matmul(x, y, rows, inner, cols));
}
NATIVE(n_transpose) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0);
  uint32_t rows = u32_at(vm, a, 1), cols = u32_at(vm, a, 2);
  RESULT(pgpu_transpose(x, rows, cols));
}
NATIVE(n_add_row) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0), *row = BUFFER(1);
  uint32_t rows = u32_at(vm, a, 2), cols = u32_at(vm, a, 3);
  RESULT(pgpu_add_row(x, row, rows, cols));
}
NATIVE(n_row_norms) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0);
  uint32_t rows = u32_at(vm, a, 1), cols = u32_at(vm, a, 2);
  RESULT(pgpu_row_norms(x, rows, cols));
}
NATIVE(n_pixels) {
  UNUSED;
  int op = op_at(vm, a, 0, pgpu_pixel_name, PGPU_PIXEL_COUNT, "pixel");
  pgpu_buffer *x = BUFFER(1);
  float p = num_at(vm, a, 2), q = num_at(vm, a, 3);
  RESULT(pgpu_pixels((pgpu_pixel_op)op, x, p, q));
}
NATIVE(n_convolve) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0);
  uint32_t w = u32_at(vm, a, 1), h = u32_at(vm, a, 2);
  pgpu_buffer *k = BUFFER(3);
  uint32_t kw = u32_at(vm, a, 4), kh = u32_at(vm, a, 5);
  float bias = num_at(vm, a, 6);
  RESULT(pgpu_convolve(x, w, h, k, kw, kh, bias));
}
NATIVE(n_sobel) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0);
  uint32_t w = u32_at(vm, a, 1), h = u32_at(vm, a, 2);
  RESULT(pgpu_sobel(x, w, h));
}
NATIVE(n_resize) {
  UNUSED;
  pgpu_buffer *x = BUFFER(0);
  uint32_t w = u32_at(vm, a, 1), h = u32_at(vm, a, 2), tw = u32_at(vm, a, 3), th = u32_at(vm, a, 4);
  bool smooth = bool_at(vm, a, 5);
  RESULT(pgpu_resize(x, w, h, tw, th, smooth));
}

/* ---- user kernels --------------------------------------------------------------- */
NATIVE(n_kernel_new) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  const char *name = text_at(vm, a, 1), *wgsl = text_at(vm, a, 2), *entry = text_at(vm, a, 3);
  return vm->has_error ? val_nil() : give(vm, H_KERNEL, pgpu_kernel_new(d, name, wgsl, entry), d);
}
FREE_NATIVE(n_kernel_free, H_KERNEL, pgpu_kernel_free)
/* kernel, buffers, parameter types ("fiu"), parameters, groups x, y, z */
NATIVE(n_kernel_run) {
  UNUSED;
  pgpu_kernel *k = handle_at(vm, a, 0, H_KERNEL);
  List *ids = list_at(vm, a, 1);
  const char *types = text_at(vm, a, 2);
  List *values = list_at(vm, a, 3);
  if (vm->has_error) return val_nil();
  int n = values->len;
  if ((int)strlen(types) != n || n > PGPU_MAX_PARAMS || ids->len > PGPU_MAX_BINDINGS) {
    vm_raise_msg(vm, "gpu.kernel", "%d buffers and %d parameters with %d types; at most %d and %d",
                 ids->len, n, (int)strlen(types), PGPU_MAX_BINDINGS, PGPU_MAX_PARAMS);
    return val_nil();
  }
  uint32_t params[PGPU_MAX_PARAMS], groups[3];
  for (int i = 0; i < n; i++) {
    Value v = values->items[i];
    float f = (float)(v.tag == VAL_INT ? (double)v.i : v.tag == VAL_NUM ? v.n : NAN);
    double whole = v.tag == VAL_INT ? (double)v.i : v.tag == VAL_NUM ? v.n : NAN;
    if (types[i] == 'f' && !isnan(whole)) memcpy(&params[i], &f, 4);
    else if (types[i] == 'i' && whole == floor(whole) && whole >= INT32_MIN && whole <= INT32_MAX)
      params[i] = (uint32_t)(int32_t)whole;
    else if (types[i] == 'u' && whole == floor(whole) && whole >= 0 && whole <= UINT32_MAX)
      params[i] = (uint32_t)whole;
    else {
      vm_raise_msg(vm, "gpu.kernel", "parameter %d does not fit type '%c' (f, i or u)", i, types[i]);
      return val_nil();
    }
  }
  pgpu_buffer *buffers[PGPU_MAX_BINDINGS];
  for (int i = 0; i < ids->len; i++) buffers[i] = handle_at(vm, ids->items, i, H_BUFFER);
  for (int i = 0; i < 3; i++) groups[i] = u32_at(vm, a, 4 + i);
  if (vm->has_error) return val_nil();
  return nothing(vm, pgpu_kernel_run(k, buffers, ids->len, params, n, groups));
}

/* ---- profiler ---------------------------------------------------------------------- */
NATIVE(n_profile_start) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  if (d) pgpu_profile_start(d);
  return val_nil();
}
NATIVE(n_profile_stop) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  if (d) pgpu_profile_stop(d);
  return val_nil();
}
NATIVE(n_profile_rows) {
  UNUSED;
  pgpu_device *d = DEVICE(0);
  if (!d) return val_nil();
  const pgpu_profile_row *rows;
  int n = pgpu_profile_rows(d, &rows);
  List *l = list_new(vm, n);
  vm_push(vm, val_obj(l));
  for (int i = 0; i < n; i++) {
    Map *m = map_new(vm, 8);
    list_push_value(vm, l, val_obj(m));
    put_text(vm, m, "name", rows[i].name);
    put(vm, m, "calls", val_int(rows[i].calls));
    put(vm, m, "total_ms", val_num(rows[i].total_ms));
    put(vm, m, "min_ms", val_num(rows[i].min_ms));
    put(vm, m, "max_ms", val_num(rows[i].max_ms));
  }
  vm_pop(vm);
  return val_obj(l);
}

static const NativeEntry TABLE[] = {
    {"gpu_devices", n_devices, 0}, {"gpu_problem", n_problem, 0}, {"gpu_library", n_library, 0},
    {"gpu_open", n_open, 1}, {"gpu_open_index", n_open_index, 1}, {"gpu_close", n_close, 1},
    {"gpu_info", n_info, 1}, {"gpu_stats", n_stats, 1}, {"gpu_flush", n_flush, 1},
    {"gpu_finish", n_finish, 1},
    {"gpu_buffer_new", n_buffer_new, 3}, {"gpu_buffer_from", n_buffer_from, 3},
    {"gpu_buffer_from_ints", n_buffer_from, 3}, {"gpu_buffer_free", n_buffer_free, 1},
    {"gpu_write", n_write, 3}, {"gpu_write_ints", n_write, 3}, {"gpu_copy", n_copy, 5},
    {"gpu_read", n_read, 3}, {"gpu_read_ints", n_read_ints, 3},
    {"gpu_read_start", n_read_start, 3}, {"gpu_read_ready", n_read_ready, 1},
    {"gpu_read_finish", n_read_finish, 1}, {"gpu_read_finish_ints", n_read_finish_ints, 1},
    {"gpu_read_free", n_read_free, 1},
    {"gpu_scope_begin", n_scope_begin, 0}, {"gpu_scope_end", n_scope_end, 1},
    {"gpu_keep", n_keep, 1},
    {"gpu_fence", n_fence, 1}, {"gpu_fence_done", n_fence_done, 1},
    {"gpu_fence_wait", n_fence_wait, 1}, {"gpu_fence_free", n_fence_free, 1},
    {"gpu_binary", n_binary, 3}, {"gpu_unary", n_unary, 4}, {"gpu_axpy", n_axpy, 3},
    {"gpu_range", n_range, 4}, {"gpu_random", n_random, 3}, {"gpu_reduce", n_reduce, 3},
    {"gpu_fold", n_fold, 3}, {"gpu_arg", n_arg, 2},
    {"gpu_matmul", n_matmul, 5}, {"gpu_transpose", n_transpose, 3}, {"gpu_add_row", n_add_row, 4},
    {"gpu_row_norms", n_row_norms, 3},
    {"gpu_pixels", n_pixels, 4}, {"gpu_convolve", n_convolve, 7}, {"gpu_sobel", n_sobel, 3},
    {"gpu_resize", n_resize, 6},
    {"gpu_kernel_new", n_kernel_new, 4}, {"gpu_kernel_free", n_kernel_free, 1},
    {"gpu_kernel_run", n_kernel_run, 7},
    {"gpu_profile_start", n_profile_start, 1}, {"gpu_profile_stop", n_profile_stop, 1},
    {"gpu_profile_rows", n_profile_rows, 1},
    {NULL, NULL, 0}};

const NativeEntry *pgpu_native_find(const char *name) {
  if (strncmp(name, "gpu_", 4) != 0) return NULL;
  for (int i = 0; TABLE[i].name; i++)
    if (!strcmp(TABLE[i].name, name)) return &TABLE[i];
  return NULL;
}
