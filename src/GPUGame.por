# GPUGame: large particle systems for POORIA Game.
#
#   let sparks be GPUGame.burst(gpu, 50000, 400.0, 300.0, 250.0, 2.0, 7).
#   ... every frame ...
#   GPUGame.update(sparks, seconds).
#   let points be GPUGame.positions(sparks).     # [x0, y0, x1, y1, ...]
#
# The motion is that of POORIA Game's Particles.update(): gravity, then drag,
# then movement. The number of particles is fixed; one whose life has run out
# keeps its place in the list, and alive() tells which those are.

use GPU.

type GpuParticles {
  count as Int, gravity as Num, drag as Num,
  x as GpuBuffer, y as GpuBuffer, vx as GpuBuffer, vy as GpuBuffer, life as GpuBuffer
}

native list_push(xs as List[Any], v as Any) as List[Any].

function make(gpu as GpuDevice, x as List[Num], y as List[Num], vx as List[Num], vy as List[Num], life as List[Num], gravity as Num, drag as Num) as GpuParticles
  if len(y) != len(x) or len(vx) != len(x) or len(vy) != len(x) or len(life) != len(x) then
    raise "the particle lists must have the same length".
  end
  return GpuParticles {
    count: len(x), gravity: gravity, drag: drag,
    x: GPU.nums(gpu, x), y: GPU.nums(gpu, y), vx: GPU.nums(gpu, vx), vy: GPU.nums(gpu, vy), life: GPU.nums(gpu, life)
  }.
end

# Particles flying outwards from (x, y) with 30% to 100% of speed, living 50%
# to 100% of life seconds. No gravity and no drag until you set them.
function burst(gpu as GpuDevice, count as Int, x as Num, y as Num, speed as Num, life as Num, seed as Int) as GpuParticles
  let mark be GPU.random(gpu, count, seed).
  let angle be GPU.scale(mark, 6.283185307179586).
  let spread be GPU.random(gpu, count, seed + 1).
  let velocity be GPU.each("scale", spread, 0.7 * speed, 0.3 * speed).
  let across be GPU.cos(angle).
  let down be GPU.sin(angle).
  let age be GPU.random(gpu, count, seed + 2).
  let out be GpuParticles {
    count: count, gravity: 0.0, drag: 0.0,
    x: GPU.fill(gpu, count, x), y: GPU.fill(gpu, count, y),
    vx: GPU.mul(across, velocity), vy: GPU.mul(down, velocity),
    life: GPU.each("scale", age, 0.5 * life, 0.5 * life)
  }.
  for b in [mark, angle, spread, velocity, across, down, age] do
    GPU.free(b).
  end
  return out.
end

function free(p as GpuParticles) as Void
  for b in [p.x, p.y, p.vx, p.vy, p.life] do
    GPU.free(b).
  end
end

function update(p as GpuParticles, seconds as Num) as Void
  let keep be 1.0 - p.drag * seconds.
  if keep < 0.0 then
    set keep to 0.0.
  end
  let old be [p.x, p.y, p.vx, p.vy, p.life].
  set p.life to GPU.shift(p.life, -seconds).
  set p.vy to GPU.each("scale", p.vy, keep, p.gravity * seconds * keep).
  set p.vx to GPU.scale(p.vx, keep).
  set p.x to GPU.axpy(seconds, p.vx, p.x).
  set p.y to GPU.axpy(seconds, p.vy, p.y).
  for b in old do
    GPU.free(b).
  end
end

# x and y of every particle, one after the other. Waits for the GPU.
function positions(p as GpuParticles) as List[Num]
  let xs be GPU.read_later(p.x).
  let ys be GPU.read(p.y).
  let out as List[Num] be [].
  let i be 0.
  for x in GPU.take(xs) do
    list_push(out, x).
    list_push(out, ys[i]).
    set i to i + 1.
  end
  return out.
end

# For every particle, whether it still lives.
function alive(p as GpuParticles) as List[Bool]
  let out as List[Bool] be [].
  for life in GPU.read(p.life) do
    list_push(out, life > 0.0).
  end
  return out.
end
