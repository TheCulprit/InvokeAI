import type { PointerInput, Vec2 } from '@workbench/canvas-engine/types';

import { createEngineStores } from '@workbench/canvas-engine/engineStores';
import { applyToPoint } from '@workbench/canvas-engine/math/mat2d';
import { rectCorners } from '@workbench/canvas-engine/transform/perspectiveMath';
import { expect, it, vi } from 'vitest';

import type { ToolContext } from './tool';

import { createDistortTool } from './distortTool';
import { layerMatrix } from './moveHitTest';

it('drags one corner through affine placement and zoom, preserves temporary holds and restores a canceled drag', () => {
  const stores = createEngineStores();
  const transform = { x: 100, y: 30, scaleX: -2, scaleY: 3, rotation: Math.PI / 3 };
  const rect = { x: -10, y: 5, width: 40, height: 30 };
  const corners = rectCorners(rect);
  stores.transformSession.set({
    layerId: 'sign',
    startTransform: transform,
    transform,
    distort: { rect, corners, startCorners: corners },
  });
  let frame: (() => void) | null = null;
  const apply = vi.fn(),
    cancel = vi.fn();
  const ctx = {
    stores,
    viewport: { documentToScreen: (p: Vec2) => ({ x: p.x * 2, y: p.y * 2 }) },
    scheduleFrame: (task: () => void) => {
      frame = task;
      return () => {
        frame = null;
      };
    },
    updateDistortCorners: (next: readonly Vec2[]) => {
      const session = stores.transformSession.get()!;
      stores.transformSession.set({ ...session, distort: { ...session.distort!, corners: next } });
    },
    applyTransform: apply,
    cancelTransform: cancel,
    updateCursor: vi.fn(),
  } as unknown as ToolContext;
  const pointer = (p: Vec2): PointerInput => {
    const documentPoint = applyToPoint(layerMatrix(transform), p);
    return {
      documentPoint,
      screenPoint: { x: documentPoint.x * 2, y: documentPoint.y * 2 },
      buttons: 1,
      pointerType: 'mouse',
      pressure: 0.5,
      timeStamp: 0,
      modifiers: { alt: false, ctrl: false, meta: false, shift: false },
    };
  };
  const tool = createDistortTool();
  tool.onPointerDown!(ctx, pointer(corners[0]!));
  const moved = pointer({ x: -5, y: 8 });
  tool.onPointerMove!(ctx, moved, [moved]);
  expect(stores.transformSession.get()!.distort!.corners).toEqual(corners);
  frame!();
  expect(stores.transformSession.get()!.distort!.corners[0]!.x).toBeCloseTo(-5);
  expect(stores.transformSession.get()!.distort!.corners[0]!.y).toBeCloseTo(8);
  expect(stores.transformSession.get()!.distort!.corners.slice(1)).toEqual(corners.slice(1));
  tool.onPointerCancel!(ctx);
  expect(stores.transformSession.get()!.distort!.corners).toEqual(corners);
  tool.onDeactivate!(ctx, { temporary: true });
  tool.onActivate!(ctx, { temporary: true });
  expect(cancel).not.toHaveBeenCalled();
  expect(tool.onKeyCommand!(ctx, 'apply')).toBe(true);
  expect(apply).toHaveBeenCalledOnce();
  tool.onDeactivate!(ctx);
  expect(cancel).toHaveBeenCalledOnce();
});
