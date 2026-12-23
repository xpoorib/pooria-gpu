// Per-pixel operations on 0xRRGGBBAA. $EXPR is filled in by pgpu_ops.c.
struct Params { n: u32, a: f32, b: f32 }
@group(0) @binding(0) var<storage, read> img: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

// The integer luma POORIA Graphics uses.
fn luma(c: u32) -> u32 {
  return ((c >> 24u) * 299u + ((c >> 16u) & 255u) * 587u + ((c >> 8u) & 255u) * 114u) / 1000u;
}
fn grey(v: u32, c: u32) -> u32 { return v * 0x01010100u + (c & 255u); }
fn level(v: u32) -> u32 {
  return u32(clamp((f32(v) - 127.5) * p.b + 127.5 + p.a, 0.0, 255.0) + 0.5);
}
fn adjust(c: u32) -> u32 {
  return (level(c >> 24u) << 24u) | (level((c >> 16u) & 255u) << 16u)
       | (level((c >> 8u) & 255u) << 8u) | (c & 255u);
}
fn op(c: u32) -> u32 { return $EXPR; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 256u;
  if (i < p.n) { out[i] = op(img[i]); }
}
