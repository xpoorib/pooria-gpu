# Compiling POORIA to GPU kernels

**This does not exist.** Kernels are written in WGSL today. This is a study of what it would take to write them in POORIA, based on the language's source at `b52ee81`.

The goal would be something like this, for a function that uses a small part of the language:

```
# Not valid today.
kernel function brighten(i as Int, pixels as List[Num], out as List[Num], amount as Num)
  set out[i] to pixels[i] * amount.
end
```

## Where a compiler could attach

| Approach | Finding |
| --- | --- |
| **From the syntax tree, in the language's compiler** | Works. After `sema_analyze()` in `src/compile.c`, every expression carries its type and every name is resolved, and loops and conditions are still whole. `codegen_module()` runs next; a WGSL generator could stand beside it. The tree is freed after compilation, so this has to happen inside the compiler: it cannot be done from this repository alone. |
| From bytecode, at run time | Possible from here, but poor. A native function can reach the bytecode of a function value. It holds no types (`OP_ADD` serves integers, numbers and texts), so they would have to be inferred, and loops would have to be reconstructed from jumps. WGSL has no `goto`. |
| By calling the function with recorded values | Impossible. This is how Python libraries do it, but POORIA records cannot define `+`, so an expression cannot be recorded. |

## What a kernel could contain

| POORIA | WGSL | |
| --- | --- | --- |
| `let`, `fix`, `set`, `if`, `while`, `for … from … to`, `break`, `continue`, `return` | the same | direct |
| `Bool`, comparisons, `and`, `or`, `not` | the same | direct |
| `/` and `%` on `Int` | the same rounding | direct, except for zero, see below |
| records of numbers | structs | direct |
| `List[Num]`, `List[Int]` parameters | storage buffers | fixed length, passed as `GpuBuffer` |
| `Math.sin` and the like | built-in functions | less accurate |
| functions that call functions | the same | no recursion, no function values |
| `Text`, `Map`, `Any`, making lists, closures, `raise`, `attempt`, natives, `print` | nothing | rejected with an error that names the line |

## Where the same code would mean something else

These are the real difficulty. The syntax is a matter of a few hundred lines.

| | POORIA | GPU | Proposal |
| --- | --- | --- | --- |
| `Num` | 64-bit | 32-bit | say so in the documentation; compare with a tolerance |
| `Int` | 64-bit | 32-bit | reject constants that do not fit |
| `Int` overflow | raises `fault` | wraps around | count it, see below |
| division by zero | raises `fault` | `a / 0` is `a` | count it |
| index out of range | raises `fault` | reads or writes some other element, or nothing | check every index and count it |
| order of execution | one after the other | all at once | reject writes to any element but `[i]`, unless the author asks for them |

A kernel cannot raise an error. It can add to a counter in an extra buffer, and `run` can check the counter afterwards and raise `fault`. That costs a read per run, so there should be a way to switch it off.

## A plan

1. **In pooria-language:** a pass between `sema_analyze()` and `codegen_module()` that checks a marked function against the table above and writes WGSL for it. The function is still compiled to bytecode as usual, so the CPU fallback comes for free.
2. **A way to reach the result:** a native such as `gpu_source(f)` that returns the WGSL and the parameter types of a marked function. `GPUKernel` needs nothing else; it already takes WGSL, buffers, parameters and a fallback.
3. **Tests:** run every kernel both ways and compare, as the tests here do with built-in operations.

Loops over one index with element-wise access come first. Reductions, workgroup memory and atomics have no counterpart in POORIA and should stay in WGSL or in the built-in operations.

Until then, `GPUKernel.make_with_fallback()` with one version in WGSL and one in POORIA gives the same result with more typing.
