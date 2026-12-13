import type { Vec2 } from '@workbench/canvas-engine/types';

import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';
import { applyToPoint, invert } from '@workbench/canvas-engine/math/mat2d';
import { isDistortEligible } from '@workbench/canvas-engine/transform/perspectiveMath';

import type { Tool, ToolContext } from './tool';

import { layerMatrix } from './moveHitTest';

export const createDistortTool = (): Tool => {
  let gesture: { index: number; corners: readonly Vec2[]; from: (p: Vec2) => Vec2; start: Vec2 } | null = null;
  let hovering = false;
  let cancelFrame: (() => void) | null = null;
  let pending: readonly Vec2[] | null = null;
  const flush = (ctx: ToolContext) => {
    cancelFrame?.();
    cancelFrame = null;
    if (pending) {
      ctx.updateDistortCorners?.(pending);
      pending = null;
    }
  };
  const hit = (ctx: ToolContext, point: Vec2): number => {
    const session = ctx.stores.transformSession.get();
    if (!session?.distort || session.processing) {
      return -1;
    }
    const matrix = layerMatrix(session.transform);
    return session.distort.corners.findIndex((p) => {
      const screen = ctx.viewport.documentToScreen(applyToPoint(matrix, p));
      return Math.hypot(screen.x - point.x, screen.y - point.y) <= 10;
    });
  };
  const begin = (ctx: ToolContext) => {
    const doc = ctx.getDocument();
    const layer = doc?.selectedLayerId ? getDocumentLayer(doc, doc.selectedLayerId) : null;
    if (layer && isDistortEligible(layer)) {
      ctx.requestLayerRasterization?.(layer.id);
      ctx.beginDistort?.(layer.id);
    }
  };
  return {
    id: 'distort',
    cursor: () => (gesture ? 'grabbing' : hovering ? 'grab' : 'default'),
    onActivate: (ctx, options) => {
      if (!options?.temporary) {
        begin(ctx);
      }
    },
    onDeactivate: (ctx, options) => {
      flush(ctx);
      gesture = null;
      hovering = false;
      if (!options?.temporary) {
        ctx.cancelTransform?.();
      }
    },
    onKeyCommand: (ctx, command) => {
      if (gesture) {
        return false;
      }
      if (!ctx.stores.transformSession.get()?.distort) {
        return false;
      }
      if (command === 'apply') {
        ctx.applyTransform?.();
      } else {
        ctx.cancelTransform?.();
      }
      return true;
    },
    onPointerDown: (ctx, input) => {
      if ((input.buttons & 1) === 0) {
        return;
      }
      if (!ctx.stores.transformSession.get()) {
        begin(ctx);
      }
      const session = ctx.stores.transformSession.get();
      const index = hit(ctx, input.screenPoint);
      const inverse = session ? invert(layerMatrix(session.transform)) : null;
      if (index < 0 || !session?.distort || !inverse) {
        return;
      }
      const from = (p: Vec2) => applyToPoint(inverse, p);
      gesture = { index, corners: session.distort.corners, from, start: from(input.documentPoint) };
    },
    onPointerMove: (ctx, input) => {
      if (!gesture) {
        const next = hit(ctx, input.screenPoint) >= 0;
        if (next !== hovering) {
          hovering = next;
          ctx.updateCursor();
        }
        return;
      }
      const point = gesture.from(input.documentPoint);
      const original = gesture.corners[gesture.index]!;
      pending = gesture.corners.map((p, index) =>
        index === gesture!.index
          ? {
              x: original.x + point.x - gesture!.start.x,
              y: original.y + point.y - gesture!.start.y,
            }
          : p
      );
      if (!cancelFrame) {
        cancelFrame = ctx.scheduleFrame(() => {
          cancelFrame = null;
          flush(ctx);
        });
      }
    },
    onPointerUp: (ctx) => {
      flush(ctx);
      gesture = null;
    },
    onPointerCancel: (ctx) => {
      cancelFrame?.();
      cancelFrame = null;
      pending = null;
      if (gesture) {
        ctx.updateDistortCorners?.(gesture.corners);
      }
      gesture = null;
    },
    onDocumentChanged: (ctx) => {
      if (!ctx.stores.transformSession.get()?.distort) {
        cancelFrame?.();
        cancelFrame = null;
        pending = null;
        gesture = null;
      }
    },
  };
};
