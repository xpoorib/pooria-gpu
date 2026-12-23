// out[i] = op(x[i], y[i]). $EXPR is filled in by pgpu_ops.c.
struct Params { n: u32, nan_bits: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

// WGSL leaves pow() open for a negative base; this follows C's powf().
fn power(a: f32, b: f32) -> f32 {
  if (b == 0.0) { return 1.0; }
  if (a >= 0.0) { return pow(a, b); }
  if (b != floor(b)) { return bitcast<f32>(p.nan_bits); }
  let r = pow(-a, b);
  return select(r, -r, abs(b) % 2.0 == 1.0);
}

fn op(a: f32, b: f32) -> f32 { return $EXPR; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 256u;
  if (i < p.n) { out[i] = op(x[i], y[i]); }
}
