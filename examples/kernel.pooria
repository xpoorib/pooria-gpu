# Your own compute shader: Conway's game of life, with a POORIA fallback that
# plays by the same rules where WGSL cannot run.
use GPU.
use GPUKernel.
use Collections.

fix SIZE be 64.
fix GENERATIONS be 200.

fix LIFE be "
struct Params { size: u32 }
@group(0) @binding(0) var<storage, read> now: array<u32>;
@group(0) @binding(1) var<storage, read_write> after: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.size || id.y >= p.size) { return; }
  var around = 0u;
  for (var dy = 0u; dy < 3u; dy++) {
    for (var dx = 0u; dx < 3u; dx++) {
      if (dx == 1u && dy == 1u) { continue; }
      let x = (id.x + dx + p.size - 1u) % p.size;   // the board wraps around
      let y = (id.y + dy + p.size - 1u) % p.size;
      around += now[y * p.size + x];
    }
  }
  let cell = id.y * p.size + id.x;
  after[cell] = select(0u, 1u, around == 3u || (around == 2u && now[cell] == 1u));
}".

function in_pooria(buffers as List[GpuBuffer], params as List[Num]) as Void
  let now be GPU.read_ints(buffers[0]).
  let after as List[Int] be [].
  for y from 0 to SIZE - 1 do
    for x from 0 to SIZE - 1 do
      let around be 0.
      for dy from 0 to 2 do
        for dx from 0 to 2 do
          if not (dx == 1 and dy == 1) then
            set around to around + now[(y + dy + SIZE - 1) % SIZE * SIZE + (x + dx + SIZE - 1) % SIZE].
          end
        end
      end
      if around == 3 or (around == 2 and now[y * SIZE + x] == 1) then
        Collections.push(after, 1).
      else
        Collections.push(after, 0).
      end
    end
  end
  GPU.write_ints(buffers[1], 0, after).
end

# Plays from the same start on any device and returns the last board.
function play(gpu as GpuDevice, generations as Int) as List[Int]
  let start as List[Int] be [].
  for r in GPU.read(GPU.random(gpu, SIZE * SIZE, 5)) do
    if r < 0.3 then
      Collections.push(start, 1).
    else
      Collections.push(start, 0).
    end
  end
  let now be GPU.words(gpu, start).
  let after be GPU.empty(gpu, "u32", SIZE * SIZE).
  let life be GPUKernel.make_with_fallback(gpu, "life", LIFE, in_pooria).
  let groups be GPUKernel.groups(SIZE, 8).
  for i from 1 to generations do
    GPUKernel.run_3d(life, [now, after], "u", [SIZE], groups, groups, 1).
    let swap be now.
    set now to after.
    set after to swap.
  end
  return GPU.read_ints(now).
end

let gpu be GPU.open().
print("playing " + to_text(GENERATIONS) + " generations on " + gpu.name).
let board be play(gpu, GENERATIONS).
GPU.close(gpu).

let cpu be GPU.open_as("cpu").
assert(to_text(board) == to_text(play(cpu, GENERATIONS)), "the kernel and the fallback disagree").
GPU.close(cpu).

for y from 0 to 15 do
  let line be "".
  for x from 0 to SIZE - 1 do
    if board[y * SIZE + x] == 1 then
      set line to line + "#".
    else
      set line to line + ".".
    end
  end
  print(line).
end
print("kernel and fallback agree on all " + to_text(SIZE * SIZE) + " cells").
