# GPUAI: vector search on the GPU, for retrieval with POORIA AI.
#
#   let index be GPUAI.index(gpu, vectors).              # once
#   let hits be GPUAI.retrieve(index, query, documents, 5).
#   let prompt be AI.rag_prompt(question, hits).
#
# retrieve() returns what AI.retrieve() returns: maps with text, score (cosine
# similarity) and index, best first. Scores are single precision, so two that
# differ by less than about 0.000001 may swap places.

use GPU.
use GPUMatrix.
use Conversion.

type GpuIndex { count as Int, width as Int, unit as GpuMatrix, lengths as List[Num] }

native list_push(xs as List[Any], v as Any) as List[Any].
native list_insert(xs as List[Any], at as Int, v as Any) as List[Any].
native list_pop(xs as List[Any]) as Any.

# vectors: lists of numbers of one length, such as embeddings.
function index(gpu as GpuDevice, vectors as List[Any]) as GpuIndex
  if len(vectors) == 0 then
    raise "an index needs at least one vector".
  end
  let width be len(Conversion.expect_list(vectors[0])).
  let flat as List[Num] be [].
  for entry in vectors do
    let vector be Conversion.expect_list(entry).
    if len(vector) != width or width == 0 then
      raise "all vectors of an index must have the same length".
    end
    for v in vector do
      list_push(flat, Conversion.expect_num(v)).
    end
  end
  let raw be GPUMatrix.from_list(gpu, len(vectors), width, flat).
  let norms be GPUMatrix.row_norms(raw).
  let lengths be GPU.read(norms).
  # divide every row by its length: transposed, that is adding up columns
  let ones be GPU.fill(gpu, width, 1.0).
  let safe be GPU.clamp(norms, 0.000000000000000001, 1000000000000000000.0).
  let spread be GPUMatrix.multiply(GPUMatrix.of(safe, len(vectors), 1), GPUMatrix.of(ones, 1, width)).
  let unit be GPUMatrix.of(GPU.div(raw.data, spread.data), len(vectors), width).
  GPUMatrix.free(raw).
  GPU.free(norms).
  GPU.free(ones).
  GPU.free(safe).
  GPUMatrix.free(spread).
  return GpuIndex { count: len(vectors), width: width, unit: unit, lengths: lengths }.
end

function free(index as GpuIndex) as Void
  GPUMatrix.free(index.unit).
end

# The cosine similarity of the query with every vector, in the order they were
# given. As in POORIA AI, -2.0 stands for a vector without a direction.
function scores(index as GpuIndex, query as List[Any]) as List[Num]
  let flat as List[Num] be [].
  for v in query do
    list_push(flat, Conversion.expect_num(v)).
  end
  if len(flat) != index.width then
    raise "the query has " + to_text(len(flat)) + " numbers, the index " + to_text(index.width).
  end
  let q be GPU.nums(GpuDevice { id: index.unit.data.device, name: "", api: "", kind: "" }, flat).
  let length be GPU.norm(q).
  let out be GPUMatrix.apply(index.unit, q).
  let result be GPU.read(out).
  GPU.free(q).
  GPU.free(out).
  for i from 0 to index.count - 1 do
    if length == 0.0 or index.lengths[i] == 0.0 then
      set result[i] to -2.0.
    else
      set result[i] to result[i] / length.
    end
  end
  return result.
end

function retrieve(index as GpuIndex, query as List[Any], documents as List[Any], limit as Int) as List[Any]
  let best as List[Any] be [].
  if len(documents) != index.count or limit <= 0 then
    return best.
  end
  let all be scores(index, query).
  let kept as List[Num] be [].     # the scores of best, best first
  for i from 0 to len(all) - 1 do
    let score be all[i].
    if score > -1.5 and (len(kept) < limit or score > kept[len(kept) - 1]) then
      let at be len(kept).
      while at > 0 and kept[at - 1] < score do
        set at to at - 1.
      end
      list_insert(kept, at, score).
      list_insert(best, at, {"text": documents[i], "score": score, "index": i}).
      if len(kept) > limit then
        list_pop(kept).
        list_pop(best).
      end
    end
  end
  return best.
end
