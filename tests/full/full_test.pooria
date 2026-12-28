# GPUAI against POORIA AI and GPUGraphics against POORIA Graphics, on every
# device. Needs `tools/build.sh full`; run with
# `bin/por-gpu-full run tests/full/full_test.por`.
use GPU.
use GPUImage.
use GPUGraphics.
use GPUAI.
use AI.
use Image.
use Math.
use Conversion.

native list_push(xs as List[Any], v as Any) as List[Any].

let state be 12345.
function next() as Int
  set state to (state * 1103515245 + 12345) % 2147483648.
  return state / 65536.
end

let pixels as List[Int] be [].
for i from 0 to 61 * 43 - 1 do
  list_push(pixels, (next() % 256) * 16777216 + (next() % 256) * 65536 + (next() % 256) * 256 + 255).
end

let vectors as List[Any] be [].
let documents as List[Any] be [].
for i from 0 to 399 do
  let vector as List[Num] be [].
  for j from 1 to 48 do
    let part as Num be next() % 2001 - 1000.
    list_push(vector, part / 1000.0).
  end
  list_push(vectors, vector).
  list_push(documents, "document " + to_text(i)).
end
let zeros as List[Num] be [].
for j from 1 to 48 do
  list_push(zeros, 0.0).
end
set vectors[7] to zeros.

function same_pixels(got as GpuImage, want as Image, what as Text) as Void
  let a be GPUImage.to_pixels(got).
  let b be Image.pixels(want).
  assert(len(a) == len(b), what + ": size").
  for i from 0 to len(a) - 1 do
    assert(a[i] == b[i], what + ": pixel " + to_text(i) + " is " + to_text(a[i]) + " instead of " + to_text(b[i])).
  end
  GPUImage.free(got).
  Image.dispose(want).
end

let index be 0.
for device in GPU.devices() do
  let gpu be GPU.open_index(index).
  set index to index + 1.
  print("testing " + gpu.name + " (" + gpu.api + ", " + gpu.kind + ")").

  let picture be Image.from_pixels(61, 43, pixels).
  let fast be GPUGraphics.upload(gpu, picture).
  let back be GPUGraphics.download(fast).
  same_pixels(GPUGraphics.upload(gpu, back), Image.from_pixels(61, 43, pixels), "there and back").
  let gray be Image.from_pixels(61, 43, pixels).
  Image.grayscale(gray).
  same_pixels(GPUImage.grayscale(fast), gray, "grayscale").
  let inverted be Image.from_pixels(61, 43, pixels).
  Image.invert(inverted).
  same_pixels(GPUImage.invert(fast), inverted, "invert").
  let split be Image.from_pixels(61, 43, pixels).
  Image.threshold(split, 128).
  same_pixels(GPUImage.threshold(fast, 128), split, "threshold").
  for radius in [1, 2, 3, 5] do
    let soft be Image.from_pixels(61, 43, pixels).
    Image.blur(soft, radius).
    same_pixels(GPUGraphics.blur(fast, radius), soft, "blur " + to_text(radius)).
  end

  let search be GPUAI.index(gpu, vectors).
  for query_at in [0, 11, 399] do
    let query be Conversion.expect_list(vectors[query_at]).
    let scores be GPUAI.scores(search, query).
    for i from 0 to len(scores) - 1 do
      let want be AI.cosine_similarity(query, Conversion.expect_list(vectors[i])).
      assert(Math.abs(scores[i] - want) < 0.000001, "score " + to_text(i) + ": " + to_text(scores[i]) + " instead of " + to_text(want)).
    end
    let hits be GPUAI.retrieve(search, query, documents, 10).
    let wanted be AI.retrieve(query, documents, vectors, 10).
    assert(len(hits) == len(wanted), "as many hits").
    for i from 0 to len(hits) - 1 do
      let got be Conversion.expect_map(hits[i]).
      let want be Conversion.expect_map(wanted[i]).
      assert(got["index"] == want["index"] and got["text"] == want["text"], "hit " + to_text(i)).
    end
  end
  assert(GPUAI.scores(search, zeros)[0] == -2.0, "a query without a direction").
  assert(len(GPUAI.retrieve(search, zeros, documents, 5)) == 0, "finds nothing").
  assert(len(GPUAI.retrieve(search, zeros, [], 5)) == 0, "one document for each vector").
  GPUAI.free(search).
  assert(len(AI.rag_prompt("which?", AI.retrieve(zeros, documents, vectors, 1))) >= 0, "AI still works").
  GPU.close(gpu).
end
