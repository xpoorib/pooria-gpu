// Counter-based uniform numbers in [0, 1): PCG-hash of seed and index. Integer
// arithmetic only, so every device produces the same bits.
struct Params { n: u32, seed: u32 }
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<uniform> p: Params;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 256u;
  if (i < p.n) { out[i] = f32(pcg(i + pcg(p.seed)) >> 8u) * 0.000000059604644775390625; }
}
