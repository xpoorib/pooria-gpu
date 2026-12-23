/* The WebGPU backend: wgpu-native, loaded at run time.
 *
 * Three facts about wgpu-native shape this file:
 *   - Submitting an invalid command buffer aborts the process, so every command
 *     buffer is finished inside an error scope and thrown away when that
 *     reports anything (see submit()).
 *   - Releasing a buffer that queued work still uses is safe (it is reference
 *     counted); destroying one is not, so buffers are never destroyed.
 *   - The C ABI changes between major versions, so any other than the one the
 *     vendored headers describe is refused. */
#define _GNU_SOURCE
#include "pgpu_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wgpu.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#define WGPU_MAJOR 29

/* ---- the library ---------------------------------------------------------- */
#define FUNCTIONS(X) \
  X(GetVersion) X(CreateInstance) X(InstanceRelease) X(InstanceEnumerateAdapters) X(AdapterGetInfo) \
  X(AdapterInfoFreeMembers) X(AdapterGetLimits) X(AdapterHasFeature) X(AdapterRequestDevice) \
  X(DeviceGetQueue) X(DevicePoll) X(DevicePushErrorScope) X(DevicePopErrorScope) \
  X(DeviceCreateBuffer) X(DeviceCreateShaderModule) X(DeviceCreateComputePipeline) \
  X(DeviceCreateBindGroup) X(DeviceCreateCommandEncoder) X(DeviceCreateQuerySet) \
  X(DeviceRelease) X(QueueRelease) X(BufferRelease) X(ShaderModuleRelease) \
  X(ComputePipelineRelease) X(BindGroupLayoutRelease) X(BindGroupRelease) \
  X(CommandEncoderRelease) X(CommandBufferRelease) X(ComputePassEncoderRelease) \
  X(QuerySetRelease) X(ComputePipelineGetBindGroupLayout) \
  X(CommandEncoderBeginComputePass) X(CommandEncoderCopyBufferToBuffer) \
  X(CommandEncoderResolveQuerySet) X(CommandEncoderFinish) \
  X(ComputePassEncoderSetPipeline) X(ComputePassEncoderSetBindGroup) \
  X(ComputePassEncoderDispatchWorkgroups) X(ComputePassEncoderEnd) \
  X(QueueSubmit) X(QueueWriteBuffer) X(QueueOnSubmittedWorkDone) \
  X(QueueGetTimestampPeriod) X(BufferMapAsync) X(BufferGetConstMappedRange) X(BufferUnmap)
#define X(name) static __typeof__(&wgpu##name) p##name;
FUNCTIONS(X)
#undef X

static char problem[1024], library[1200];
const char *pgpu_webgpu_problem(void) { return problem; }
const char *pgpu_webgpu_library(void) { return library; }

#ifdef _WIN32
#define LIBRARY_NAME "wgpu_native.dll"
static void *lib_open(const char *path) {
  wchar_t wide[1024];
  if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, 1024)) return NULL;
  return (void *)LoadLibraryExW(wide, NULL, 0);
}
static void *lib_symbol(void *lib, const char *name) {
  return (void *)(uintptr_t)GetProcAddress((HMODULE)lib, name);
}
static bool program_dir(char *out, size_t size) {
  wchar_t wide[1024];
  DWORD n = GetModuleFileNameW(NULL, wide, 1024);
  return n > 0 && n < 1024 && WideCharToMultiByte(CP_UTF8, 0, wide, -1, out, (int)size, NULL, NULL);
}
#else
#ifdef __APPLE__
#define LIBRARY_NAME "libwgpu_native.dylib"
static bool program_dir(char *out, size_t size) {
  char raw[1024], real[4096];
  uint32_t n = sizeof raw;
  if (_NSGetExecutablePath(raw, &n) != 0 || !realpath(raw, real)) return false;
  return (size_t)snprintf(out, size, "%s", real) < size;
}
#else
#define LIBRARY_NAME "libwgpu_native.so"
static bool program_dir(char *out, size_t size) {
  ssize_t n = readlink("/proc/self/exe", out, size - 1);
  if (n <= 0) return false;
  out[n] = 0;
  return true;
}
#endif
static void *lib_open(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void *lib_symbol(void *lib, const char *name) { return dlsym(lib, name); }
#endif

/* POORIA_GPU_LIBRARY, then next to the program, then ../lib. Off Windows the
 * system's library path is the last resort; the current directory never is. */
static void *find_library(void) {
  const char *forced = getenv("POORIA_GPU_LIBRARY");
  if (forced && *forced) {
    void *lib = lib_open(forced);
    if (lib) snprintf(library, sizeof library, "%s", forced);
    else snprintf(problem, sizeof problem, "cannot load POORIA_GPU_LIBRARY=%s", forced);
    return lib;
  }
  char dir[1024];
  if (program_dir(dir, sizeof dir)) {
    char *slash = strrchr(dir, '/'), *back = strrchr(dir, '\\');
    if (!slash || (back && back > slash)) slash = back;
    if (slash) *slash = 0;
    static const char *const places[] = {"%s/%s", "%s/../lib/%s"};
    for (int i = 0; i < 2; i++) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
      snprintf(library, sizeof library, places[i], dir, LIBRARY_NAME);
#pragma GCC diagnostic pop
      void *lib = lib_open(library);
      if (lib) return lib;
    }
  }
#ifndef _WIN32
  void *lib = lib_open(LIBRARY_NAME);
  if (lib) {
    snprintf(library, sizeof library, "%s", LIBRARY_NAME);
    return lib;
  }
#endif
  library[0] = 0;
  snprintf(problem, sizeof problem, "%s was not found next to the program (tools/fetch_wgpu.py "
           "installs it; POORIA_GPU_LIBRARY can name it)", LIBRARY_NAME);
  return NULL;
}

static bool load(void) {
  static int state;  /* 0 not tried, 1 loaded, -1 failed */
  if (state) return state > 0;
  state = -1;
  void *lib = find_library();
  if (!lib) return false;
  char path[sizeof library];
  memcpy(path, library, sizeof path);
  library[0] = 0;
#define X(name) \
  p##name = (__typeof__(p##name))(uintptr_t)lib_symbol(lib, "wgpu" #name); \
  if (!p##name) { \
    snprintf(problem, sizeof problem, "%.800s has no wgpu" #name "()", path); \
    return false; \
  }
  FUNCTIONS(X)
#undef X
  uint32_t v = pGetVersion();
  if (v >> 24 != WGPU_MAJOR) {
    snprintf(problem, sizeof problem, "%.800s is wgpu-native %u, but version %d is needed", path,
             v >> 24, WGPU_MAJOR);
    return false;
  }
  snprintf(library, sizeof library, "wgpu-native %u.%u.%u.%u (%.1000s)", v >> 24, (v >> 16) & 255,
           (v >> 8) & 255, v & 255, path);
  state = 1;
  return true;
}

/* ---- discovery ------------------------------------------------------------ */
static WGPUInstance instance;  /* kept, like the adapters, until the process ends */
static WGPUAdapter adapters[PGPU_MAX_DEVICES];

static WGPUStringView view(const char *s) { return (WGPUStringView){s, strlen(s)}; }
static void take(char *out, size_t size, WGPUStringView s) {
  size_t n = !s.data ? 0 : s.length == WGPU_STRLEN ? strlen(s.data) : s.length;
  if (n >= size) n = size - 1;
  if (n) memcpy(out, s.data, n);
  out[n] = 0;
}

/* APIs in order of preference: the platform's own first. */
static const struct { WGPUBackendType type; const char *name; WGPUInstanceBackend bit; } apis[] = {
    {WGPUBackendType_Metal, "metal", WGPUInstanceBackend_Metal},
    {WGPUBackendType_D3D12, "d3d12", WGPUInstanceBackend_DX12},
    {WGPUBackendType_Vulkan, "vulkan", WGPUInstanceBackend_Vulkan},
    {WGPUBackendType_OpenGL, "gl", WGPUInstanceBackend_GL},
    {WGPUBackendType_OpenGLES, "gl", WGPUInstanceBackend_GL}};
#define NAPIS (int)(sizeof apis / sizeof *apis)

static const char *vendor_name(uint32_t id) {
  static const struct { uint32_t id; const char *name; } vendors[] = {
      {0x8086, "Intel"}, {0x10de, "NVIDIA"}, {0x1002, "AMD"}, {0x1022, "AMD"}, {0x106b, "Apple"},
      {0x13b5, "Arm"}, {0x5143, "Qualcomm"}, {0x1010, "Imagination"}, {0x10005, "Mesa"},
      {0x1414, "Microsoft"}, {0x1ae0, "Google"}, {0x15ad, "VMware"}, {0x1af4, "virtio"}};
  for (size_t i = 0; i < sizeof vendors / sizeof *vendors; i++)
    if (vendors[i].id == id) return vendors[i].name;
  return "";
}

static bool describe(WGPUAdapter adapter, pgpu_info *out, int *api) {
  WGPUAdapterInfo info;
  memset(&info, 0, sizeof info);
  if (pAdapterGetInfo(adapter, &info) != WGPUStatus_Success) return false;
  memset(out, 0, sizeof *out);
  *api = 0;
  while (*api < NAPIS && apis[*api].type != info.backendType) ++*api;
  take(out->name, sizeof out->name, info.device);
  take(out->driver, sizeof out->driver, info.description);
  out->vendor_id = info.vendorID;
  out->device_id = info.deviceID;
  snprintf(out->vendor, sizeof out->vendor, "%s", vendor_name(info.vendorID));
  if (!out->vendor[0]) take(out->vendor, sizeof out->vendor, info.vendor);
  switch (info.adapterType) {
    case WGPUAdapterType_DiscreteGPU: out->kind = PGPU_KIND_DISCRETE; break;
    case WGPUAdapterType_IntegratedGPU: out->kind = PGPU_KIND_INTEGRATED; break;
    case WGPUAdapterType_CPU: out->kind = PGPU_KIND_SOFTWARE; break;
    default: out->kind = PGPU_KIND_UNKNOWN;
  }
  if (out->kind != PGPU_KIND_SOFTWARE &&
      (strstr(out->name, "irtual") || strstr(out->name, "irtio") || strstr(out->name, "VMware")))
    out->kind = PGPU_KIND_VIRTUAL;
  if (strstr(out->name, "llvmpipe") || strstr(out->name, "Basic Render Driver"))
    out->kind = PGPU_KIND_SOFTWARE;
  pAdapterInfoFreeMembers(info);
  if (*api == NAPIS) return false;
  snprintf(out->api, sizeof out->api, "%s", apis[*api].name);

  WGPULimits limits;
  memset(&limits, 0, sizeof limits);
  if (pAdapterGetLimits(adapter, &limits) != WGPUStatus_Success) return false;
  uint64_t most = limits.maxBufferSize < limits.maxStorageBufferBindingSize
                      ? limits.maxBufferSize : limits.maxStorageBufferBindingSize;
  if (most > (1ull << 34) - 4) most = (1ull << 34) - 4;  /* element counts are u32 */
  out->max_buffer_bytes = most & ~3ull;
  out->max_kernel_buffers = limits.maxStorageBuffersPerShaderStage;
  out->max_workgroups = limits.maxComputeWorkgroupsPerDimension;
  out->max_workgroup_size = limits.maxComputeInvocationsPerWorkgroup;
  out->workgroup_memory = limits.maxComputeWorkgroupStorageSize;
  out->timestamps = pAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery);
  out->float16 = pAdapterHasFeature(adapter, WGPUFeatureName_ShaderF16);
  out->subgroups = pAdapterHasFeature(adapter, WGPUFeatureName_Subgroups);
  /* what the built-in kernels need; old OpenGL drivers may offer less */
  if (out->max_workgroup_size < 256 || limits.maxComputeWorkgroupSizeX < 256 ||
      limits.maxComputeWorkgroupSizeY < 16 || out->max_kernel_buffers < 4 ||
      out->workgroup_memory < 2048 || out->max_workgroups < 1024) {
    snprintf(problem, sizeof problem, "'%s' (%s) is too limited for compute", out->name, out->api);
    return false;
  }
  return true;
}

int pgpu_webgpu_discover(pgpu_info *list, int n) {
  problem[0] = 0;
  const char *off = getenv("POORIA_GPU_DISABLE");
  if (off && *off && strcmp(off, "0") != 0) {
    snprintf(problem, sizeof problem, "switched off by POORIA_GPU_DISABLE");
    return n;
  }
  if (!load()) return n;
  WGPUInstanceExtras extras;
  memset(&extras, 0, sizeof extras);
  extras.chain.sType = (WGPUSType)WGPUSType_InstanceExtras;
  extras.backends = WGPUInstanceBackend_Primary;
  const char *api = getenv("POORIA_GPU_API");
  if (api && *api) {
    int i = 0;
    while (i < NAPIS && strcmp(apis[i].name, api) != 0) i++;
    if (i == NAPIS) {
      snprintf(problem, sizeof problem, "POORIA_GPU_API=%.60s is not vulkan, metal, d3d12 or gl",
               api);
      return n;
    }
    extras.backends = apis[i].bit;
  }
  WGPUInstanceDescriptor desc;
  memset(&desc, 0, sizeof desc);
  desc.nextInChain = &extras.chain;
  instance = pCreateInstance(&desc);
  if (!instance) {
    snprintf(problem, sizeof problem, "wgpu-native could not start");
    return n;
  }
  size_t found = pInstanceEnumerateAdapters(instance, NULL, NULL);
  WGPUAdapter *all = found ? calloc(found, sizeof *all) : NULL;
  if (!all) {
    pInstanceRelease(instance);
    instance = NULL;
    snprintf(problem, sizeof problem, "no graphics driver with Vulkan, Metal or Direct3D 12");
    return n;
  }
  pInstanceEnumerateAdapters(instance, NULL, all);
  int order[PGPU_MAX_DEVICES];
  for (size_t i = 0; i < found && n < PGPU_MAX_DEVICES - 1; i++) {
    pgpu_info info;
    int rank;
    if (!describe(all[i], &info, &rank)) continue;
    int at = n++;
    for (; at > 0 && order[at - 1] > rank; at--) {
      list[at] = list[at - 1];
      adapters[at] = adapters[at - 1];
      order[at] = order[at - 1];
    }
    list[at] = info;
    adapters[at] = all[i];
    order[at] = rank;
  }
  if (n > 0) problem[0] = 0;
  else if (!problem[0]) snprintf(problem, sizeof problem, "no usable graphics adapter");
  free(all);
  return n;
}

/* ---- device state --------------------------------------------------------- */
#define BATCH 64      /* dispatches recorded before a submit */
#define SLOT 256      /* bytes per parameter block: the strictest alignment */

/* Shared with a callback that may outlive the object that waits for it. */
typedef struct { int state; bool orphan; } Signal;  /* 0 pending, 1 ok, -1 failed */
static void signal_set(void *userdata, bool ok) {
  Signal *s = userdata;
  if (s->orphan) free(s);
  else s->state = ok ? 1 : -1;
}
static void signal_drop(Signal *s) {
  if (!s) return;
  if (s->state) free(s);
  else s->orphan = true;
}

typedef struct Timing {  /* one submitted batch whose timestamps are on the way */
  struct Timing *next;
  WGPUBuffer buffer;
  Signal *signal;
  int count;
  char names[BATCH][48];
} Timing;

typedef struct Gpu {
  WGPUDevice device;
  WGPUQueue queue;
  WGPUCommandEncoder encoder;  /* NULL when nothing is recorded */
  int recorded;                /* commands in the encoder */
  int slots;                   /* parameter blocks in use */
  uint64_t batch;              /* number of the batch being recorded */
  WGPUBuffer params;
  uint8_t *param_bytes;        /* BATCH blocks, written to params on submit */
  WGPUComputePipeline pipelines[OP_COUNT];
  WGPUBindGroupLayout layouts[OP_COUNT];
  double tick_ns;
  WGPUQuerySet queries;
  Timing *now, *timings;
  bool lost, closed;
  char lost_text[300], error[1500];  /* the first uncaptured error */
  struct Gpu *next_closed;
} Gpu;

static void on_device(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message,
                      void *out, void *text) {
  if (status == WGPURequestDeviceStatus_Success) *(WGPUDevice *)out = device;
  else take(text, 300, message);
}
static void on_error(WGPUDevice const *device, WGPUErrorType type, WGPUStringView message,
                     void *userdata, void *unused) {
  (void)device; (void)type; (void)unused;
  Gpu *g = userdata;
  if (!g->error[0]) take(g->error, sizeof g->error, message);
}
static void on_lost(WGPUDevice const *device, WGPUDeviceLostReason reason, WGPUStringView message,
                    void *userdata, void *unused) {
  (void)device; (void)unused;
  Gpu *g = userdata;
  if (reason == WGPUDeviceLostReason_Destroyed || g->closed) return;
  g->lost = true;
  take(g->lost_text, sizeof g->lost_text, message);
}

typedef struct { WGPUErrorType type; char text[1500]; } Scope;
static void on_scope(WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message,
                     void *userdata, void *unused) {
  (void)status; (void)unused;
  Scope *s = userdata;
  s->type = type;
  take(s->text, sizeof s->text, message);
}
static void scope_open(Gpu *g) {
  pDevicePushErrorScope(g->device, WGPUErrorFilter_OutOfMemory);
  pDevicePushErrorScope(g->device, WGPUErrorFilter_Validation);
}
/* Skips "Validation Error / Caused by: / In wgpu...", which means nothing to
 * a POORIA program, and trailing blank lines. */
static const char *plain(char *text) {
  size_t n = strlen(text);
  while (n && (text[n - 1] == '\n' || text[n - 1] == ' ')) text[--n] = 0;
  char *in = strstr(text, "In wgpu"), *line = in ? strchr(in, '\n') : NULL;
  if (!line) return text;
  while (*line == '\n' || *line == ' ') line++;
  return *line ? line : text;
}
static bool scope_close(Gpu *g, const char *kind, const char *what) {
  Scope s[2] = {{.type = WGPUErrorType_NoError}, {.type = WGPUErrorType_NoError}};
  for (int i = 0; i < 2; i++) {
    WGPUPopErrorScopeCallbackInfo cb = {.mode = WGPUCallbackMode_AllowSpontaneous,
                                        .callback = on_scope, .userdata1 = &s[i]};
    pDevicePopErrorScope(g->device, cb);
  }
  if (s[1].type != WGPUErrorType_NoError)
    return pgpu_fail("gpu.memory", "%s: the device is out of memory", what);
  if (s[0].type != WGPUErrorType_NoError) return pgpu_fail(kind, "%s: %s", what, plain(s[0].text));
  return true;
}

static bool healthy(Gpu *g) {
  if (g->lost) return pgpu_fail("gpu.lost", "the GPU was lost: %s", g->lost_text);
  if (g->error[0]) {
    char text[sizeof g->error];
    memcpy(text, g->error, sizeof text);
    g->error[0] = 0;
    return pgpu_fail("gpu.device", "%s", plain(text));
  }
  return true;
}

static WGPUBuffer buffer_new(Gpu *g, uint64_t bytes, WGPUBufferUsage usage, const char *what) {
  if (!healthy(g)) return NULL;
  WGPUBufferDescriptor desc;
  memset(&desc, 0, sizeof desc);
  desc.size = bytes;
  desc.usage = usage;
  scope_open(g);
  WGPUBuffer b = pDeviceCreateBuffer(g->device, &desc);
  if (scope_close(g, "gpu.memory", what) && b) return b;
  if (b) pBufferRelease(b);
  return NULL;
}

/* ---- recording and submitting --------------------------------------------- */
static void on_map(WGPUMapAsyncStatus status, WGPUStringView message, void *signal, void *unused) {
  (void)message; (void)unused;
  signal_set(signal, status == WGPUMapAsyncStatus_Success);
}
static Signal *map_start(WGPUBuffer b, uint64_t bytes) {
  Signal *s = calloc(1, sizeof *s);
  if (!s) { pgpu_fail("gpu.memory", "out of memory"); return NULL; }
  WGPUBufferMapCallbackInfo cb = {.mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_map,
                                  .userdata1 = s};
  pBufferMapAsync(b, WGPUMapMode_Read, 0, bytes, cb);
  return s;
}

static bool encoder_open(Gpu *g) {
  if (g->encoder) return true;
  if (!healthy(g)) return false;
  WGPUCommandEncoderDescriptor desc;
  memset(&desc, 0, sizeof desc);
  g->encoder = pDeviceCreateCommandEncoder(g->device, &desc);
  return g->encoder != NULL || pgpu_fail("gpu.device", "cannot record commands");
}

static void timing_free(Timing *t) {
  if (t->buffer) pBufferRelease(t->buffer);
  signal_drop(t->signal);
  free(t);
}

/* Submits what is recorded. A batch the driver would refuse is dropped here,
 * before wgpuQueueSubmit() could abort the process over it. */
static bool submit(pgpu_device *d, const char *kind, const char *what) {
  Gpu *g = d->impl;
  if (!g->encoder) return healthy(g);
  Timing *t = g->now;
  g->now = NULL;
  WGPUBuffer resolved = NULL;
  scope_open(g);
  if (t && t->count) {
    WGPUBufferDescriptor desc;
    memset(&desc, 0, sizeof desc);
    desc.size = (uint64_t)t->count * 16;
    desc.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
    resolved = pDeviceCreateBuffer(g->device, &desc);
    desc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    t->buffer = pDeviceCreateBuffer(g->device, &desc);
    pCommandEncoderResolveQuerySet(g->encoder, g->queries, 0, (uint32_t)t->count * 2, resolved, 0);
    pCommandEncoderCopyBufferToBuffer(g->encoder, resolved, 0, t->buffer, 0, desc.size);
  }
  if (g->slots) pQueueWriteBuffer(g->queue, g->params, 0, g->param_bytes, (size_t)g->slots * SLOT);
  WGPUCommandBuffer commands = pCommandEncoderFinish(g->encoder, NULL);
  bool ok = scope_close(g, kind, what) && healthy(g);
  if (ok) {
    pQueueSubmit(g->queue, 1, &commands);
    d->stats.submits++;
  }
  if (commands) pCommandBufferRelease(commands);
  pCommandEncoderRelease(g->encoder);
  if (resolved) pBufferRelease(resolved);
  if (t && ok && t->count && (t->signal = map_start(t->buffer, (uint64_t)t->count * 16))) {
    t->next = g->timings;
    g->timings = t;
  } else if (t) {
    timing_free(t);
  }
  g->encoder = NULL;
  g->recorded = g->slots = 0;
  g->batch++;
  return ok;
}
static bool wg_flush(pgpu_device *d) { return submit(d, "gpu.device", "the GPU refused the work"); }

static bool record(pgpu_device *d, WGPUComputePipeline pipeline, WGPUBindGroupLayout layout,
                   const char *name, pgpu_buffer *const *buffers, int nbuffers,
                   const uint32_t *params, int nparams, const uint32_t groups[3]) {
  Gpu *g = d->impl;
  if (!encoder_open(g)) return false;
  WGPUBindGroupEntry entries[PGPU_MAX_BINDINGS + 1];
  memset(entries, 0, sizeof entries);
  for (int i = 0; i < nbuffers; i++) {
    entries[i].binding = (uint32_t)i;
    entries[i].buffer = buffers[i]->mem;
    entries[i].size = buffers[i]->length * 4;
    buffers[i]->batch = g->batch;
  }
  int n = nbuffers;
  if (nparams) {
    uint8_t *slot = g->param_bytes + g->slots * SLOT;
    memset(slot, 0, SLOT);
    memcpy(slot, params, (size_t)nparams * 4);
    entries[n].binding = (uint32_t)n;
    entries[n].buffer = g->params;
    entries[n].offset = (uint64_t)g->slots++ * SLOT;
    entries[n++].size = SLOT;
  }
  WGPUBindGroupDescriptor group_desc;
  memset(&group_desc, 0, sizeof group_desc);
  group_desc.layout = layout;
  group_desc.entries = entries;
  group_desc.entryCount = (size_t)n;
  WGPUBindGroup group = pDeviceCreateBindGroup(g->device, &group_desc);

  WGPUPassTimestampWrites stamps;
  memset(&stamps, 0, sizeof stamps);
  WGPUComputePassDescriptor pass_desc;
  memset(&pass_desc, 0, sizeof pass_desc);
  if (d->profiling && g->queries) {
    if (!g->now) g->now = calloc(1, sizeof *g->now);
    if (g->now) {
      int at = g->now->count++;
      snprintf(g->now->names[at], sizeof g->now->names[at], "%s", name);
      stamps.querySet = g->queries;
      stamps.beginningOfPassWriteIndex = (uint32_t)at * 2;
      stamps.endOfPassWriteIndex = (uint32_t)at * 2 + 1;
      pass_desc.timestampWrites = &stamps;
    }
  }
  WGPUComputePassEncoder pass = pCommandEncoderBeginComputePass(g->encoder, &pass_desc);
  pComputePassEncoderSetPipeline(pass, pipeline);
  if (group) pComputePassEncoderSetBindGroup(pass, 0, group, 0, NULL);
  pComputePassEncoderDispatchWorkgroups(pass, groups[0], groups[1], groups[2]);
  pComputePassEncoderEnd(pass);
  pComputePassEncoderRelease(pass);
  if (group) pBindGroupRelease(group);
  g->recorded++;
  return true;
}

/* Without device timestamps the profiler times each dispatch from the host,
 * which means submitting it alone and waiting. */
static bool host_timed(pgpu_device *d) {
  return d->profiling && !((Gpu *)d->impl)->queries;
}
static bool settle(pgpu_device *d, const char *name, double start) {
  Gpu *g = d->impl;
  if (host_timed(d)) {
    if (!wg_flush(d)) return false;
    pDevicePoll(g->device, 1, NULL);
    pgpu_profile_add(d, name, pgpu_now_ms() - start);
    return healthy(g);
  }
  return g->recorded < BATCH || wg_flush(d);
}

/* ---- pipelines ------------------------------------------------------------ */
static WGPUComputePipeline pipeline_new(Gpu *g, const char *name, const char *wgsl,
                                        const char *entry, WGPUBindGroupLayout *layout) {
  if (!healthy(g)) return NULL;
  char what[80];
  snprintf(what, sizeof what, "kernel '%.48s'", name);
  WGPUShaderSourceWGSL source;
  memset(&source, 0, sizeof source);
  source.chain.sType = WGPUSType_ShaderSourceWGSL;
  source.code = view(wgsl);
  WGPUShaderModuleDescriptor module_desc;
  memset(&module_desc, 0, sizeof module_desc);
  module_desc.nextInChain = &source.chain;
  module_desc.label = view(name);
  scope_open(g);
  WGPUShaderModule module = pDeviceCreateShaderModule(g->device, &module_desc);
  if (!scope_close(g, "gpu.kernel", what)) {
    if (module) pShaderModuleRelease(module);
    return NULL;
  }
  WGPUComputePipelineDescriptor desc;
  memset(&desc, 0, sizeof desc);
  desc.label = view(name);
  desc.compute.module = module;
  desc.compute.entryPoint = view(entry);
  scope_open(g);
  WGPUComputePipeline pipeline = pDeviceCreateComputePipeline(g->device, &desc);
  bool ok = scope_close(g, "gpu.kernel", what);
  if (ok) {
    scope_open(g);
    *layout = pComputePipelineGetBindGroupLayout(pipeline, 0);
    ok = scope_close(g, "gpu.kernel", what);
  }
  pShaderModuleRelease(module);
  if (ok) return pipeline;
  if (pipeline) pComputePipelineRelease(pipeline);
  return NULL;
}

static bool wg_op_run(pgpu_device *d, int op, pgpu_buffer *const *buffers, int nbuffers,
                      const uint32_t *params, int nparams, const uint32_t groups[3]) {
  Gpu *g = d->impl;
  if (!g->pipelines[op]) {
    g->pipelines[op] = pipeline_new(g, pgpu_op_name(op), pgpu_op_wgsl(op), "main", &g->layouts[op]);
    if (!g->pipelines[op]) return false;
  }
  if (host_timed(d) && !wg_flush(d)) return false;
  double start = pgpu_now_ms();
  const char *name = pgpu_op_name(op);
  return record(d, g->pipelines[op], g->layouts[op], name, buffers, nbuffers, params, nparams,
                groups) && settle(d, name, start);
}

static bool wg_kernel_new(pgpu_kernel *k, const char *wgsl, const char *entry) {
  WGPUBindGroupLayout layout = NULL;
  k->pipeline = pipeline_new(k->res.dev->impl, k->name, wgsl, entry, &layout);
  k->layout = layout;
  return k->pipeline != NULL;
}
static void wg_kernel_free(pgpu_kernel *k) {
  if (k->layout) pBindGroupLayoutRelease(k->layout);
  if (k->pipeline) pComputePipelineRelease(k->pipeline);
}
/* A user's shader may not fit its buffers. It gets a batch of its own, checked
 * before it is submitted, so that a mistake cannot spoil other work. */
static bool wg_kernel_run(pgpu_kernel *k, pgpu_buffer *const *buffers, int nbuffers,
                          const uint32_t *params, int nparams, const uint32_t groups[3]) {
  pgpu_device *d = k->res.dev;
  Gpu *g = d->impl;
  if (!wg_flush(d)) return false;
  char what[80];
  snprintf(what, sizeof what, "kernel '%s'", k->name);
  double start = pgpu_now_ms();
  scope_open(g);
  bool ok = record(d, k->pipeline, k->layout, k->name, buffers, nbuffers, params, nparams, groups);
  if (!scope_close(g, "gpu.kernel", what) || !ok) {
    if (g->encoder) pCommandEncoderRelease(g->encoder);
    g->encoder = NULL;
    if (g->now) timing_free(g->now);
    g->now = NULL;
    g->recorded = g->slots = 0;
    g->batch++;
    return false;
  }
  return submit(d, "gpu.kernel", what) && settle(d, k->name, start);
}

/* ---- buffers -------------------------------------------------------------- */
static bool wg_buffer_new(pgpu_buffer *b) {
  b->mem = buffer_new(b->res.dev->impl, b->length * 4,
                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                      "allocating a buffer");
  return b->mem != NULL;
}
static void wg_buffer_free(pgpu_buffer *b) { pBufferRelease(b->mem); }
static bool wg_write(pgpu_buffer *b, uint64_t at, const void *data, uint64_t bytes) {
  Gpu *g = b->res.dev->impl;
  /* writes reach the queue before recorded work, which must not see this one */
  if (g->encoder && b->batch == g->batch && !wg_flush(b->res.dev)) return false;
  if (!healthy(g)) return false;
  scope_open(g);
  pQueueWriteBuffer(g->queue, b->mem, at, data, (size_t)bytes);
  return scope_close(g, "gpu.device", "writing a buffer");
}
static bool wg_copy(pgpu_buffer *to, uint64_t to_at, pgpu_buffer *from, uint64_t from_at,
                    uint64_t bytes) {
  Gpu *g = to->res.dev->impl;
  if (!encoder_open(g)) return false;
  to->batch = from->batch = g->batch;
  pCommandEncoderCopyBufferToBuffer(g->encoder, from->mem, from_at, to->mem, to_at, bytes);
  return ++g->recorded < BATCH || wg_flush(to->res.dev);
}

typedef struct { WGPUBuffer buffer; Signal *signal; } Staging;
static bool wg_read_start(pgpu_readback *r, pgpu_buffer *b, uint64_t at) {
  pgpu_device *d = b->res.dev;
  Gpu *g = d->impl;
  Staging *s = calloc(1, sizeof *s);
  if (!s) return pgpu_fail("gpu.memory", "out of memory");
  s->buffer = buffer_new(g, r->count * 4, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst,
                         "allocating a read-back buffer");
  if (!s->buffer) { free(s); return false; }
  bool ok = encoder_open(g);
  if (ok) {
    pCommandEncoderCopyBufferToBuffer(g->encoder, b->mem, at, s->buffer, 0, r->count * 4);
    ok = wg_flush(d);
  }
  if (ok) ok = (s->signal = map_start(s->buffer, r->count * 4)) != NULL;
  if (!ok) { pBufferRelease(s->buffer); free(s); return false; }
  r->mem = s;
  return true;
}
/* Polls until the signal is set. The queue may run dry just before the
 * callback fires, hence the few extra turns. */
static bool await(Gpu *g, Signal *s) {
  for (int spare = 8; !s->state && !g->lost && spare > 0;)
    if (pDevicePoll(g->device, 1, NULL)) spare--;
  if (s->state > 0) return true;
  return healthy(g) && pgpu_fail("gpu.device", "waiting for the GPU failed");
}
static bool wg_read_ready(pgpu_readback *r) {
  Gpu *g = r->res.dev->impl;
  Staging *s = r->mem;
  if (!s->signal->state) pDevicePoll(g->device, 0, NULL);
  return s->signal->state != 0 || g->lost;  /* finish() reports a failure */
}
static bool wg_read_finish(pgpu_readback *r, void *data) {
  Gpu *g = r->res.dev->impl;
  Staging *s = r->mem;
  if (!await(g, s->signal)) return false;
  const void *mapped = pBufferGetConstMappedRange(s->buffer, 0, (size_t)r->count * 4);
  if (!mapped) return healthy(g) && pgpu_fail("gpu.device", "the result cannot be mapped");
  memcpy(data, mapped, (size_t)r->count * 4);
  return true;
}
static void wg_read_free(pgpu_readback *r) {
  Staging *s = r->mem;
  if (s->signal->state > 0) pBufferUnmap(s->buffer);
  signal_drop(s->signal);
  pBufferRelease(s->buffer);
  free(s);
}

/* ---- fences --------------------------------------------------------------- */
static void on_done(WGPUQueueWorkDoneStatus status, WGPUStringView message, void *signal,
                    void *unused) {
  (void)message; (void)unused;
  signal_set(signal, status == WGPUQueueWorkDoneStatus_Success);
}
static bool wg_fence_new(pgpu_fence *f) {
  Gpu *g = f->res.dev->impl;
  if (!wg_flush(f->res.dev)) return false;
  Signal *s = calloc(1, sizeof *s);
  if (!s) return pgpu_fail("gpu.memory", "out of memory");
  WGPUQueueWorkDoneCallbackInfo cb = {.mode = WGPUCallbackMode_AllowSpontaneous,
                                      .callback = on_done, .userdata1 = s};
  pQueueOnSubmittedWorkDone(g->queue, cb);
  f->signal = s;
  return true;
}
static bool wg_fence_done(pgpu_fence *f) {
  Signal *s = f->signal;
  if (!s->state) pDevicePoll(((Gpu *)f->res.dev->impl)->device, 0, NULL);
  return s->state != 0;
}
static bool wg_fence_wait(pgpu_fence *f) {
  Gpu *g = f->res.dev->impl;
  return await(g, f->signal) && healthy(g);
}
static void wg_fence_free(pgpu_fence *f) { signal_drop(f->signal); }

/* ---- opening and closing -------------------------------------------------- */
/* Callbacks of a closed device may still arrive, so its (small) state is kept. */
static Gpu *closed;

static void wg_close(pgpu_device *d) {
  Gpu *g = d->impl;
  g->closed = true;
  while (g->timings) {
    Timing *t = g->timings;
    g->timings = t->next;
    timing_free(t);
  }
  if (g->now) timing_free(g->now);
  for (int i = 0; i < OP_COUNT; i++) {
    if (g->layouts[i]) pBindGroupLayoutRelease(g->layouts[i]);
    if (g->pipelines[i]) pComputePipelineRelease(g->pipelines[i]);
  }
  if (g->queries) pQuerySetRelease(g->queries);
  if (g->encoder) pCommandEncoderRelease(g->encoder);
  if (g->params) pBufferRelease(g->params);
  pQueueRelease(g->queue);
  pDeviceRelease(g->device);
  free(g->param_bytes);
  g->next_closed = closed;
  closed = g;
}

static bool wg_open(pgpu_device *d) {
  Gpu *g = calloc(1, sizeof *g);
  if (g) g->param_bytes = malloc(BATCH * SLOT);
  if (!g || !g->param_bytes) { free(g); return pgpu_fail("gpu.memory", "out of memory"); }
  WGPUAdapter adapter = adapters[d->adapter];
  WGPULimits limits;
  memset(&limits, 0, sizeof limits);
  pAdapterGetLimits(adapter, &limits);  /* ask for all the adapter has */
  limits.nextInChain = NULL;
  WGPUFeatureName features[] = {WGPUFeatureName_TimestampQuery};
  WGPUDeviceDescriptor desc;
  memset(&desc, 0, sizeof desc);
  desc.requiredLimits = &limits;
  desc.requiredFeatures = features;
  desc.requiredFeatureCount = d->info.timestamps ? 1 : 0;
  desc.uncapturedErrorCallbackInfo.callback = on_error;
  desc.uncapturedErrorCallbackInfo.userdata1 = g;
  desc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  desc.deviceLostCallbackInfo.callback = on_lost;
  desc.deviceLostCallbackInfo.userdata1 = g;
  char text[300] = "";
  WGPURequestDeviceCallbackInfo cb = {.mode = WGPUCallbackMode_AllowSpontaneous,
                                      .callback = on_device, .userdata1 = &g->device,
                                      .userdata2 = text};
  pAdapterRequestDevice(adapter, &desc, cb);
  if (!g->device) {
    free(g->param_bytes);
    free(g);
    return pgpu_fail("gpu.device", "'%s' cannot be opened: %s", d->info.name, plain(text));
  }
  g->queue = pDeviceGetQueue(g->device);
  g->batch = 1;
  d->impl = g;
  g->params = buffer_new(g, BATCH * SLOT, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                         "opening the device");
  if (d->info.timestamps) {
    WGPUQuerySetDescriptor queries;
    memset(&queries, 0, sizeof queries);
    queries.type = WGPUQueryType_Timestamp;
    queries.count = BATCH * 2;
    scope_open(g);
    g->queries = pDeviceCreateQuerySet(g->device, &queries);
    if (!scope_close(g, "gpu.device", "timestamps")) {
      if (g->queries) pQuerySetRelease(g->queries);
      g->queries = NULL;
      d->info.timestamps = false;
    }
    g->tick_ns = pQueueGetTimestampPeriod(g->queue);
  }
  if (g->params) return true;
  wg_close(d);
  return false;
}

static bool wg_finish(pgpu_device *d) {
  Gpu *g = d->impl;
  bool ok = wg_flush(d);
  if (!g->lost) pDevicePoll(g->device, 1, NULL);
  return ok && healthy(g);
}
static void wg_profile_collect(pgpu_device *d) {
  Gpu *g = d->impl;
  wg_flush(d);
  while (g->timings) {
    Timing *t = g->timings;
    g->timings = t->next;
    if (await(g, t->signal)) {
      const uint64_t *ticks = pBufferGetConstMappedRange(t->buffer, 0, (size_t)t->count * 16);
      for (int i = 0; ticks && i < t->count; i++) {
        uint64_t from = ticks[2 * i], to = ticks[2 * i + 1];
        pgpu_profile_add(d, t->names[i], to > from ? (double)(to - from) * g->tick_ns / 1e6 : 0);
      }
      pBufferUnmap(t->buffer);
    }
    timing_free(t);
  }
}

const pgpu_backend pgpu_webgpu_backend = {
    wg_open, wg_close, wg_buffer_new, wg_buffer_free, wg_write, wg_copy,
    wg_read_start, wg_read_ready, wg_read_finish, wg_read_free,
    wg_fence_new, wg_fence_done, wg_fence_wait, wg_fence_free, wg_kernel_new, wg_kernel_free, wg_kernel_run,
    wg_op_run, wg_flush, wg_finish, wg_profile_collect};
