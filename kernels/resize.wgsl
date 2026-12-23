// Scaling with aligned pixel centres. Source positions are integer fractions,
// so all devices pick the same pixels; only the blend uses floats.
struct Params { w: u32, h: u32, to_w: u32, to_h: u32, smooth_: u32 }
@group(0) @binding(0) var<storage, read> img: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

struct Place { low: u32, high: u32, blend: f32 }
fn place(at: u32, size: u32, to_size: u32) -> Place {
  let den = i32(2u * to_size);
  let num = i32((2u * at + 1u) * size) - i32(to_size);
  if (num <= 0) { return Place(0u, 0u, 0.0); }
  let low = u32(num / den);
  return Place(low, min(low + 1u, size - 1u), f32(num % den) / f32(den));
}
fn rgba(x: u32, y: u32) -> vec4<f32> {
  let c = img[y * p.w + x];
  return vec4<f32>(f32(c >> 24u), f32((c >> 16u) & 255u), f32((c >> 8u) & 255u), f32(c & 255u));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.to_w || id.y >= p.to_h) { return; }
  let i = id.y * p.to_w + id.x;
  if (p.smooth_ == 0u) {
    let sx = ((2u * id.x + 1u) * p.w) / (2u * p.to_w);
    let sy = ((2u * id.y + 1u) * p.h) / (2u * p.to_h);
    out[i] = img[sy * p.w + sx];
    return;
  }
  let px = place(id.x, p.w, p.to_w);
  let py = place(id.y, p.h, p.to_h);
  let top = rgba(px.low, py.low) * (1.0 - px.blend) + rgba(px.high, py.low) * px.blend;
  let bottom = rgba(px.low, py.high) * (1.0 - px.blend) + rgba(px.high, py.high) * px.blend;
  let v = vec4<u32>(top * (1.0 - py.blend) + bottom * py.blend + 0.5);
  out[i] = (v.x << 24u) | (v.y << 16u) | (v.z << 8u) | v.w;
}
