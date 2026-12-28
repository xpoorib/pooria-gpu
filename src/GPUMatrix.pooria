# GPUMatrix: dense row-major matrices of f32 numbers.
#
#   let a be GPUMatrix.from_rows(gpu, [[1.0, 2.0], [3.0, 4.0]]).
#   print(GPUMatrix.to_rows(GPUMatrix.multiply(a, a))).   # [[7, 10], [15, 22]]
#
# matrix.data is an ordinary buffer, so GPU.relu(m.data) and friends work;
# of() turns the result back into a matrix.

use GPU.

type GpuMatrix { rows as Int, cols as Int, data as GpuBuffer }

native gpu_matmul(a as Int, b as Int, rows as Int, inner as Int, cols as Int) as Int.
native gpu_transpose(a as Int, rows as Int, cols as Int) as Int.
native gpu_add_row(a as Int, row as Int, rows as Int, cols as Int) as Int.
native gpu_row_norms(a as Int, rows as Int, cols as Int) as Int.
native list_push(xs as List[Any], v as Any) as List[Any].

function of(data as GpuBuffer, rows as Int, cols as Int) as GpuMatrix
  if rows < 1 or cols < 1 or rows * cols != data.length then
    raise "a " + to_text(rows) + " x " + to_text(cols) + " matrix does not fit " + to_text(data.length) + " elements".
  end
  return GpuMatrix { rows: rows, cols: cols, data: data }.
end

# values row after row
function from_list(gpu as GpuDevice, rows as Int, cols as Int, values as List[Num]) as GpuMatrix
  return of(GPU.nums(gpu, values), rows, cols).
end

function from_rows(gpu as GpuDevice, rows as List[List[Num]]) as GpuMatrix
  if len(rows) == 0 then
    raise "a matrix needs at least one row".
  end
  let cols be len(rows[0]).
  let flat as List[Num] be [].
  for row in rows do
    if len(row) != cols then
      raise "the rows of a matrix must have the same length".
    end
    for v in row do
      list_push(flat, v).
    end
  end
  return from_list(gpu, len(rows), cols, flat).
end

function zeros(gpu as GpuDevice, rows as Int, cols as Int) as GpuMatrix
  return of(GPU.empty(gpu, "f32", rows * cols), rows, cols).
end

function identity(gpu as GpuDevice, size as Int) as GpuMatrix
  let flat as List[Num] be [].
  for i from 0 to size * size - 1 do
    if i % (size + 1) == 0 then
      list_push(flat, 1.0).
    else
      list_push(flat, 0.0).
    end
  end
  return from_list(gpu, size, size, flat).
end

# Uniform in [low, high).
function random(gpu as GpuDevice, rows as Int, cols as Int, seed as Int, low as Num, high as Num) as GpuMatrix
  let unit be GPU.random(gpu, rows * cols, seed).
  let out be GPU.each("scale", unit, high - low, low).
  GPU.free(unit).
  return of(out, rows, cols).
end

function free(m as GpuMatrix) as Void
  GPU.free(m.data).
end

function to_list(m as GpuMatrix) as List[Num]
  return GPU.read(m.data).
end

function to_rows(m as GpuMatrix) as List[List[Num]]
  let flat be to_list(m).
  let rows as List[List[Num]] be [].
  for r from 0 to m.rows - 1 do
    let row as List[Num] be [].
    for c from 0 to m.cols - 1 do
      list_push(row, flat[r * m.cols + c]).
    end
    list_push(rows, row).
  end
  return rows.
end

function shape(m as GpuMatrix) as Text
  return to_text(m.rows) + " x " + to_text(m.cols).
end

function same_shape(a as GpuMatrix, b as GpuMatrix) as Void
  if a.rows != b.rows or a.cols != b.cols then
    raise "shapes " + shape(a) + " and " + shape(b) + " differ".
  end
end

function multiply(a as GpuMatrix, b as GpuMatrix) as GpuMatrix
  if a.cols != b.rows then
    raise "cannot multiply " + shape(a) + " by " + shape(b).
  end
  let id be gpu_matmul(a.data.id, b.data.id, a.rows, a.cols, b.cols).
  return of(GPU.buffer(id, a.data.device, "f32", a.rows * b.cols), a.rows, b.cols).
end

# Matrix times column vector.
function apply(m as GpuMatrix, v as GpuBuffer) as GpuBuffer
  let out be multiply(m, of(v, v.length, 1)).
  return out.data.
end

function transpose(m as GpuMatrix) as GpuMatrix
  let id be gpu_transpose(m.data.id, m.rows, m.cols).
  return of(GPU.buffer(id, m.data.device, "f32", m.data.length), m.cols, m.rows).
end

function add(a as GpuMatrix, b as GpuMatrix) as GpuMatrix
  same_shape(a, b).
  return of(GPU.add(a.data, b.data), a.rows, a.cols).
end

function sub(a as GpuMatrix, b as GpuMatrix) as GpuMatrix
  same_shape(a, b).
  return of(GPU.sub(a.data, b.data), a.rows, a.cols).
end

function scale(m as GpuMatrix, factor as Num) as GpuMatrix
  return of(GPU.scale(m.data, factor), m.rows, m.cols).
end

# Adds a vector to every row, for example the bias of a neural layer.
function add_row(m as GpuMatrix, row as GpuBuffer) as GpuMatrix
  let id be gpu_add_row(m.data.id, row.id, m.rows, m.cols).
  return of(GPU.buffer(id, m.data.device, "f32", m.data.length), m.rows, m.cols).
end

# The Euclidean length of every row.
function row_norms(m as GpuMatrix) as GpuBuffer
  return GPU.buffer(gpu_row_norms(m.data.id, m.rows, m.cols), m.data.device, "f32", m.rows).
end
