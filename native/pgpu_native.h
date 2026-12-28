#ifndef PGPU_NATIVE_H
#define PGPU_NATIVE_H
/* The gpu_* natives behind src/GPU*.pooria. A runtime that wants them asks this
 * function when its own table does not know a name. */
#include "vm.h"
const NativeEntry *pgpu_native_find(const char *name);
#endif
