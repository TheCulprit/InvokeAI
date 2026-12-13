import type { CanvasLayerContract } from '@workbench/canvas-engine/contracts';
import type { Rect, Vec2 } from '@workbench/canvas-engine/types';

export const isDistortEligible = (layer: CanvasLayerContract): boolean =>
  layer.type === 'raster' && (layer.source.type === 'image' || layer.source.type === 'paint') && !layer.adjustments;

export const rectCorners = (rect: Rect): readonly Vec2[] => [
  { x: rect.x, y: rect.y },
  { x: rect.x + rect.width, y: rect.y },
  { x: rect.x + rect.width, y: rect.y + rect.height },
  { x: rect.x, y: rect.y + rect.height },
];

export const validDistortCorners = (points: readonly Vec2[]): boolean =>
  points.length === 4 &&
  points.every((a, i) => {
    const b = points[(i + 1) % 4]!;
    const c = points[(i + 2) % 4]!;
    return Number.isFinite(a.x) && Number.isFinite(a.y) && (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) > 0.01;
  });

export const distortBounds = (corners: readonly Vec2[]): Rect => {
  const x = Math.floor(Math.min(...corners.map((p) => p.x)));
  const y = Math.floor(Math.min(...corners.map((p) => p.y)));
  return {
    x,
    y,
    width: Math.ceil(Math.max(...corners.map((p) => p.x))) - x,
    height: Math.ceil(Math.max(...corners.map((p) => p.y))) - y,
  };
};

/** Inverse homography maps the destination quadrilateral back into the unit square. */
export const inversePerspective = (q: readonly Vec2[]): readonly number[] => {
  const [p0, p1, p2, p3] = q as readonly [Vec2, Vec2, Vec2, Vec2];
  const dx1 = p1.x - p2.x,
    dx2 = p3.x - p2.x,
    dx3 = p0.x - p1.x + p2.x - p3.x;
  const dy1 = p1.y - p2.y,
    dy2 = p3.y - p2.y,
    dy3 = p0.y - p1.y + p2.y - p3.y;
  const det = dx1 * dy2 - dx2 * dy1;
  const g = (dx3 * dy2 - dx2 * dy3) / det;
  const h = (dx1 * dy3 - dx3 * dy1) / det;
  const a = p1.x - p0.x + g * p1.x,
    b = p3.x - p0.x + h * p3.x,
    c = p0.x;
  const d = p1.y - p0.y + g * p1.y,
    e = p3.y - p0.y + h * p3.y,
    f = p0.y;
  return [
    e - f * h,
    c * h - b,
    b * f - c * e,
    f * g - d,
    a - c * g,
    c * d - a * f,
    d * h - e * g,
    b * g - a * h,
    a * e - b * d,
  ];
};

export const samplePerspectiveRows = (
  source: ImageData,
  target: ImageData,
  bounds: Rect,
  inverse: readonly number[],
  start: number,
  end: number
): void => {
  const [a, b, c, d, e, f, g, h, i] = inverse as readonly [
    number,
    number,
    number,
    number,
    number,
    number,
    number,
    number,
    number,
  ];
  const offsets = [0, 0, 0, 0];
  const weights = [0, 0, 0, 0];
  for (let y = start; y < end; y++) {
    const py = bounds.y + ((y + 0.5) * bounds.height) / target.height;
    for (let x = 0; x < target.width; x++) {
      const px = bounds.x + ((x + 0.5) * bounds.width) / target.width;
      const z = g * px + h * py + i;
      const u = (a * px + b * py + c) / z,
        v = (d * px + e * py + f) / z;
      if (u < 0 || u > 1 || v < 0 || v > 1 || !Number.isFinite(u + v)) {
        continue;
      }
      const sx = Math.max(0, Math.min(source.width - 1, u * source.width - 0.5));
      const sy = Math.max(0, Math.min(source.height - 1, v * source.height - 0.5));
      const x0 = Math.floor(sx),
        y0 = Math.floor(sy),
        fx = sx - x0,
        fy = sy - y0;
      offsets[0] = y0 * source.width + x0;
      offsets[1] = y0 * source.width + Math.min(x0 + 1, source.width - 1);
      offsets[2] = Math.min(y0 + 1, source.height - 1) * source.width + x0;
      offsets[3] = Math.min(y0 + 1, source.height - 1) * source.width + Math.min(x0 + 1, source.width - 1);
      weights[0] = (1 - fx) * (1 - fy);
      weights[1] = fx * (1 - fy);
      weights[2] = (1 - fx) * fy;
      weights[3] = fx * fy;
      const out = (y * target.width + x) * 4;
      let alpha = 0;
      for (let j = 0; j < 4; j++) {
        alpha += source.data[offsets[j]! * 4 + 3]! * weights[j]!;
      }
      target.data[out + 3] = alpha;
      if (alpha > 0) {
        for (let channel = 0; channel < 3; channel++) {
          let value = 0;
          for (let j = 0; j < 4; j++) {
            value += source.data[offsets[j]! * 4 + channel]! * source.data[offsets[j]! * 4 + 3]! * weights[j]!;
          }
          target.data[out + channel] = value / alpha;
        }
      }
    }
  }
};
