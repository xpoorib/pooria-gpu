#!/usr/bin/env python3
"""Adds the POORIA GPU natives to a disposable pooria-language checkout.

  patch_language.py <checkout>

native_find() asks pgpu_native_find() before its own table, and the Makefile
compiles src/pgpu_*.c. The checkout may already carry the same kind of change
from POORIA Graphics or POORIA UI; the hooks do not depend on each other.
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def edit(path, done, old, new):
    text = path.read_text()
    if done in text:
        return
    if text.count(old) != 1:
        sys.exit(f"unexpected {path.name}: update tools/patch_language.py")
    path.write_text(text.replace(old, new))


edit(root / "src/natives.c", '#include "pgpu_native.h"',
     '#include "portable.h"\n', '#include "portable.h"\n#include "pgpu_native.h"\n')
edit(root / "src/natives.c", "pgpu_native_find(name)",
     "const NativeEntry *native_find(const char *name) {\n",
     "const NativeEntry *native_find(const char *name) {\n"
     "  const NativeEntry *gpu = pgpu_native_find(name);\n"
     "  if (gpu) return gpu;\n")
sources = " ".join(f"src/{p.name}" for p in sorted((root / "src").glob("pgpu_*.c")))
edit(root / "Makefile", "pgpu_native.c", "CORE_SRC = ", f"CORE_SRC = {sources} ")
