// Index of the first smallest or largest element. The first pass reads f32
// values, later passes read (index, value bits) pairs. $BETTER is < or >.
struct Params { n: u32, first_pass: u32 }
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

const LANES = 64u;
const STEPS = 64u;
struct Best { index: u32, value: f32 }
var<workgroup> lanes: array<Best, LANES>;

fn load(i: u32) -> Best {
  if (p.first_pass == 1u) { return Best(i, bitcast<f32>(x[i])); }
  return Best(x[2u * i], bitcast<f32>(x[2u * i + 1u]));
}
fn join(a: Best, b: Best) -> Best {
  if (b.value $BETTER a.value || (b.value == a.value && b.index < a.index)) { return b; }
  return a;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let g = group.x + group.y * groups.x;
  let base = g * LANES * STEPS;
  let live = base < p.n;
  var acc = load(min(base + lane, p.n - 1u));
  if (live) {
    for (var s = 1u; s < STEPS; s++) {
      let i = base + s * LANES + lane;
      if (i >= p.n) { break; }
      acc = join(acc, load(i));
    }
  }
  lanes[lane] = acc;
  workgroupBarrier();
  if (lane == 0u && live) {
    var best = lanes[0];
    for (var l = 1u; l < LANES; l++) { best = join(best, lanes[l]); }
    out[2u * g] = best.index;
    out[2u * g + 1u] = bitcast<u32>(best.value);
  }
}
