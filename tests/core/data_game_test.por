# GPUData and GPUGame against loops over the same numbers, on every device.
use GPU.
use GPUData.
use GPUGame.
use Math.
use Conversion.

native list_push(xs as List[Any], v as Any) as List[Any].

function near(got as Num, want as Num, limit as Num, what as Text) as Void
  assert(Math.abs(got - want) <= limit, what + ": " + to_text(got) + " instead of " + to_text(want)).
end

fix COUNT be 5000.
let number as Num be COUNT.
let first as List[Num] be [].
let second as List[Num] be [].
let still as List[Num] be [].
let total be 0.0.
for i from 0 to COUNT - 1 do
  let t as Num be i.
  let v be Math.sin(t * 0.37) * 10.0 + 3.0.
  list_push(first, v).
  list_push(second, 50.0 - 2.0 * v + Math.cos(t * 1.1)).
  list_push(still, 7.0).
  set total to total + v.
end
let mean be total / number.
let squares be 0.0.
let smallest be first[0].
let largest be first[0].
for v in first do
  set smallest to Math.min(smallest, v).
  set largest to Math.max(largest, v).
  set squares to squares + (v - mean) * (v - mean).
end
let deviation be Math.sqrt(squares / number).

function pearson(a as List[Num], b as List[Num]) as Num
  let n as Num be len(a).
  let ma be 0.0.
  let mb be 0.0.
  for i from 0 to len(a) - 1 do
    set ma to ma + a[i] / n.
    set mb to mb + b[i] / n.
  end
  let ab be 0.0.
  let aa be 0.0.
  let bb be 0.0.
  for i from 0 to len(a) - 1 do
    set ab to ab + (a[i] - ma) * (b[i] - mb).
    set aa to aa + (a[i] - ma) * (a[i] - ma).
    set bb to bb + (b[i] - mb) * (b[i] - mb).
  end
  return ab / Math.sqrt(aa * bb).
end

# POORIA Game's Particles.update(), written out for one particle.
function step(p as List[Num], gravity as Num, drag as Num, seconds as Num) as Void
  set p[4] to p[4] - seconds.
  set p[3] to p[3] + gravity * seconds.
  let keep be 1.0 - drag * seconds.
  if keep < 0.0 then
    set keep to 0.0.
  end
  set p[2] to p[2] * keep.
  set p[3] to p[3] * keep.
  set p[0] to p[0] + p[2] * seconds.
  set p[1] to p[1] + p[3] * seconds.
end

let index be 0.
for device in GPU.devices() do
  let gpu be GPU.open_index(index).
  set index to index + 1.
  print("testing " + gpu.name + " (" + gpu.api + ", " + gpu.kind + ")").

  let found be GPUData.describe(gpu, first).
  near(found["count"], COUNT, 0.0, "count").
  near(found["sum"], total, 0.05, "sum").
  near(found["mean"], mean, 0.00001, "mean").
  near(found["deviation"], deviation, 0.00001, "deviation").
  near(found["least"], smallest, 0.00001, "least").
  near(found["greatest"], largest, 0.00001, "greatest").

  let table be GPUData.correlations(gpu, [first, second, still]).
  near(table[0][0], 1.0, 0.00001, "a column with itself").
  near(table[0][1], pearson(first, second), 0.00001, "two columns").
  near(table[1][0], table[0][1], 0.0000001, "symmetry").
  near(table[0][2], 0.0, 0.0, "a column that never changes").
  let marks be GPUData.standardize(gpu, first).
  near(marks[17], (first[17] - mean) / deviation, 0.00001, "standardize").

  let sparks be GPUGame.make(gpu, [0.0, 10.0], [5.0, -5.0], [3.0, -40.0], [0.0, 8.0], [0.1, 9.0], 98.0, 0.5).
  let one be [0.0, 5.0, 3.0, 0.0, 0.1].
  let two be [10.0, -5.0, -40.0, 8.0, 9.0].
  for i from 1 to 120 do
    GPUGame.update(sparks, 0.016).
    step(one, 98.0, 0.5, 0.016).
    step(two, 98.0, 0.5, 0.016).
  end
  let places be GPUGame.positions(sparks).
  assert(len(places) == 4, "two numbers for each particle").
  near(places[0], one[0], 0.001, "x of the first").
  near(places[1], one[1], 0.001, "y of the first").
  near(places[2], two[0], 0.001, "x of the second").
  near(places[3], two[1], 0.001, "y of the second").
  assert(to_text(GPUGame.alive(sparks)) == "[false, true]", "only the second still lives").
  GPUGame.free(sparks).

  let before be GPU.stats(gpu)["buffers"].
  let many be GPUGame.burst(gpu, 20000, 100.0, 50.0, 30.0, 2.0, 7).
  for i from 1 to 10 do
    GPUGame.update(many, 0.1).
  end
  let spots be GPUGame.positions(many).
  for i from 0 to len(spots) / 2 - 1 do
    let away be Math.sqrt(Math.pow(spots[2 * i] - 100.0, 2.0) + Math.pow(spots[2 * i + 1] - 50.0, 2.0)).
    assert(away > 8.9 and away < 30.1, "a particle flew " + to_text(away)).
  end
  GPUGame.free(many).
  assert(GPU.stats(gpu)["buffers"] == before, "updates leave no buffers behind").
  GPU.close(gpu).
end
