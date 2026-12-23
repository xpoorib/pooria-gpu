// One reduction pass: each workgroup folds 4096 elements into one. The host
// repeats the pass until one element is left.
// $LOAD, $FIRST, $JOIN, $EXTRA and $PARAMS are filled in by pgpu_ops.c.
struct Params { n: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
$EXTRA
@group(0) @binding($PARAMS) var<uniform> p: Params;

const LANES = 64u;
const STEPS = 64u;
var<workgroup> lanes: array<f32, LANES>;

fn load(i: u32) -> f32 { return $LOAD; }
fn join(a: f32, b: f32) -> f32 { return $JOIN; }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let g = group.x + group.y * groups.x;
  let base = g * LANES * STEPS;
  let live = base < p.n;
  var acc = $FIRST;
  if (live) {
    for (var s = 0u; s < STEPS; s++) {
      let i = base + s * LANES + lane;
      if (i >= p.n) { break; }
      acc = join(acc, load(i));
    }
  }
  lanes[lane] = acc;
  workgroupBarrier();
  if (lane == 0u && live) {
    var total = lanes[0];
    for (var l = 1u; l < LANES; l++) { total = join(total, lanes[l]); }
    out[g] = total;
  }
}
