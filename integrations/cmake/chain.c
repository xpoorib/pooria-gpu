#include "pgpu_native.h"
const NativeEntry *por_core_native_find(const char *name);
const NativeEntry *pgpu_chain_find(const char *name);
const NativeEntry *pgpu_chain_find(const char *name) {
  const NativeEntry *entry = pgpu_native_find(name);
  return entry ? entry : por_core_native_find(name);
}
