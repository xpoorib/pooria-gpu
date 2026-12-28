# GPUGame against the Particles module of POORIA Game, on every device. Needs
# `tools/build.sh game`; run with `bin/pooria-game-gpu run tests/game/game_test.por`.
use GPU.
use GPUGame.
use Particles.
use Math.

native list_push(xs as List[Any], v as Any) as List[Any].

fix COUNT be 500.
fix STEPS be 60.
let x as List[Num] be [].
let y as List[Num] be [].
let vx as List[Num] be [].
let vy as List[Num] be [].
let life as List[Num] be [].
let reference be Particles.make(120.0, 0.4, 0.0, COUNT).
for i from 0 to COUNT - 1 do
  let t as Num be i.
  list_push(x, t * 1.5).
  list_push(y, 300.0 - t * 0.25).
  list_push(vx, Math.sin(t * 0.7) * 90.0).
  list_push(vy, Math.cos(t * 1.3) * 90.0).
  list_push(life, 5.0).
  Particles.emit(reference, x[i], y[i], vx[i], vy[i], 5.0, 2.0, 0).
end
for i from 1 to STEPS do
  Particles.update(reference, 0.0166).
end
assert(Particles.count(reference) == COUNT, "all still live").

let index be 0.
for device in GPU.devices() do
  let gpu be GPU.open_index(index).
  set index to index + 1.
  print("testing " + gpu.name + " (" + gpu.api + ", " + gpu.kind + ")").
  let sparks be GPUGame.make(gpu, x, y, vx, vy, life, 120.0, 0.4).
  for i from 1 to STEPS do
    GPUGame.update(sparks, 0.0166).
  end
  let places be GPUGame.positions(sparks).
  let worst be 0.0.
  for i from 0 to COUNT - 1 do
    set worst to Math.max(worst, Math.abs(places[2 * i] - reference.items[i].x)).
    set worst to Math.max(worst, Math.abs(places[2 * i + 1] - reference.items[i].y)).
  end
  print("largest distance from Particles.update(): " + to_text(worst) + " pixels").
  assert(worst < 0.002, "the same motion").
  GPUGame.free(sparks).
  GPU.close(gpu).
end
