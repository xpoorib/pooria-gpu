# GPUData: statistics on columns of numbers.
#
#   print(GPUData.describe(gpu, prices)).
#   print(GPUData.correlations(gpu, [prices, sizes, ages])).
#
# POORIA Data has no table type yet, so a column is a plain List[Num] here.
# Numbers are rounded to single precision (about 7 digits) on the GPU.

use GPU.
use GPUMatrix.

native sqrt(x as Num) as Num.
native list_push(xs as List[Any], v as Any) as List[Any].

# count, sum, mean, least, greatest and deviation. The last is the population
# standard deviation.
function describe(gpu as GpuDevice, column as List[Num]) as Map[Text, Num]
  let x be GPU.nums(gpu, column).
  let count as Num be len(column).
  let total be GPU.sum(x).
  let centred be GPU.shift(x, -(total / count)).
  let result as Map[Text, Num] be {
    "count": count,
    "sum": total,
    "mean": total / count,
    "least": GPU.least(x),
    "greatest": GPU.greatest(x),
    "deviation": sqrt(GPU.dot(centred, centred) / count)
  }.
  GPU.free(x).
  GPU.free(centred).
  return result.
end

# (x - mean) / deviation as a buffer; zeros for a column that never changes.
function standardized(gpu as GpuDevice, column as List[Num]) as GpuBuffer
  let x be GPU.nums(gpu, column).
  let centred be GPU.shift(x, -GPU.mean(x)).
  let count as Num be len(column).
  let deviation be sqrt(GPU.dot(centred, centred) / count).
  let factor as Num be 0.0.
  if deviation > 0.0 then
    set factor to 1.0 / deviation.
  end
  let out be GPU.scale(centred, factor).
  GPU.free(x).
  GPU.free(centred).
  return out.
end

function standardize(gpu as GpuDevice, column as List[Num]) as List[Num]
  let out be standardized(gpu, column).
  let values be GPU.read(out).
  GPU.free(out).
  return values.
end

# The Pearson correlation of every pair of columns. A column that never
# changes correlates with nothing: 0.0.
function correlations(gpu as GpuDevice, columns as List[List[Num]]) as List[List[Num]]
  if len(columns) == 0 then
    let none as List[List[Num]] be [].
    return none.
  end
  let count be len(columns[0]).
  let table be GPUMatrix.zeros(gpu, len(columns), count).
  for i from 0 to len(columns) - 1 do
    if len(columns[i]) != count then
      raise "the columns must have the same length".
    end
    let row be standardized(gpu, columns[i]).
    GPU.copy_part(table.data, i * count, row, 0, count).
    GPU.free(row).
  end
  let turned be GPUMatrix.transpose(table).
  let product be GPUMatrix.multiply(table, turned).
  let rows be GPUMatrix.to_rows(product).
  let n as Num be count.
  for row in rows do
    for i from 0 to len(row) - 1 do
      set row[i] to row[i] / n.
    end
  end
  GPUMatrix.free(table).
  GPUMatrix.free(turned).
  GPUMatrix.free(product).
  return rows.
end
