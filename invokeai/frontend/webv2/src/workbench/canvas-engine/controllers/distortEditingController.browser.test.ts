import type { CanvasRasterLayerContractV2 } from '@workbench/canvas-engine/contracts';
import type { TransformSession } from '@workbench/canvas-engine/engineStores';

import { documentFrom, layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createDomRasterBackend } from '@workbench/canvas-engine/render/raster';
import { describe, it, expect, vi } from 'vitest';
import { page } from 'vitest/browser';

import { createLayerOperationHarness } from './layerOperationHarness.testing';
import { TransformEditingController } from './transformEditingController';

const setup = () => {
  const backend = createDomRasterBackend();
  const layer = {
    ...layerContract('sign'),
    source: { type: 'paint', bitmap: { imageName: 'sign.png', width: 40, height: 40 }, offset: { x: 0, y: 0 } },
  } as CanvasRasterLayerContractV2;
  const h = createLayerOperationHarness(documentFrom([layer], layer.id), { backend });
  const surface = backend.createSurface(40, 40);
  surface.ctx.fillStyle = '#ff0000';
  surface.ctx.fillRect(0, 0, 20, 40);
  surface.ctx.fillStyle = '#0000ff';
  surface.ctx.fillRect(20, 0, 20, 40);
  h.layers.publishRasterized(layer.id, { x: 0, y: 0, width: 40, height: 40 }, surface);
  let session: TransformSession | null = null;
  const refusal = vi.fn();
  const controller = new TransformEditingController({
    backend,
    ctx: h.ctx,
    canEdit: () => true,
    commitStructural: vi.fn(),
    enterTool: vi.fn(),
    getCache: (id) => h.layers.get(id) ?? null,
    getDocument: h.document,
    getUserToolId: () => 'distort',
    hasFloatingSelection: () => false,
    getFloatingSelection: () => null,
    setFloatingTransform: () => false,
    invalidate: vi.fn(),
    isGestureActive: () => false,
    peekCacheRect: (id) => h.layers.peek(id)?.rect,
    pending: { get: () => null, set: vi.fn() },
    rebaseLineEnd: vi.fn(),
    reportRefusal: refusal,
    select: vi.fn(),
    session: {
      get: () => session,
      set: (next) => {
        session = next;
      },
    },
    setOverride: vi.fn(),
  });
  return { h, controller, layer, session: () => session, refusal };
};
const quad = [
  { x: 10, y: 0 },
  { x: 30, y: 0 },
  { x: 40, y: 40 },
  { x: 0, y: 40 },
];

describe('Distort raster editing', () => {
  it('projects a sign into a trapezoid, commits one bake and restores exact pixels through undo/redo', async () => {
    const { h, controller, layer, session, refusal } = setup();
    const raw = h.layers.get(layer.id)!.surface.ctx.getImageData(0, 0, 40, 40);
    controller.beginDistort(layer.id);
    controller.updateDistortCorners(quad);
    expect(controller.flip(layer.id, 'horizontal', 'Flip')).toEqual({ status: 'busy' });
    controller.update({ ...layer.transform, x: 99 });
    expect(session()?.transform).toEqual(layer.transform);
    const preview = controller.getDistortPreview()!;
    const previewPixels = preview.surface.ctx.getImageData(0, 0, 40, 40);
    const pixel = (x: number, y: number) =>
      Array.from(previewPixels.data.slice((y * 40 + x) * 4, (y * 40 + x) * 4 + 4));
    expect(pixel(2, 2)).toEqual([0, 0, 0, 0]);
    expect(pixel(15, 2)).toEqual([255, 0, 0, 255]);
    expect(pixel(25, 2)).toEqual([0, 0, 255, 255]);
    expect(pixel(2, 37)).toEqual([255, 0, 0, 255]);
    const evidence = document.createElement('section');
    evidence.style.cssText =
      'background:#252833;color:white;padding:12px;display:flex;gap:12px;width:360px;font:14px sans-serif';
    for (const [label, pixels] of [
      ['Original', raw],
      ['Distort preview', previewPixels],
    ] as const) {
      const figure = document.createElement('figure');
      figure.style.margin = '0';
      const caption = document.createElement('figcaption');
      caption.textContent = label;
      const canvas = document.createElement('canvas');
      canvas.width = 40;
      canvas.height = 40;
      canvas.style.cssText = 'width:160px;height:160px;background:#555;margin-top:12px';
      canvas.getContext('2d')!.putImageData(pixels, 0, 0);
      figure.append(caption, canvas);
      evidence.append(figure);
    }
    document.body.append(evidence);
    try {
      await page.screenshot({ path: '../../../../artifacts/distort/perspective-pixels.png' });
    } finally {
      evidence.remove();
    }
    controller.apply();
    await vi.waitFor(() => expect(session()).toBeNull());
    expect(refusal).not.toHaveBeenCalled();
    expect(h.committedEdits).toHaveLength(1);
    const baked = h.layers.get(layer.id)!.surface.ctx.getImageData(0, 0, 40, 40);
    expect([...baked.data]).toEqual([...previewPixels.data]);
    expect(h.reservedBytes()).toBe(0);
    expect(await h.history.undo()).toEqual({ status: 'applied' });
    expect([...h.layers.get(layer.id)!.surface.ctx.getImageData(0, 0, 40, 40).data]).toEqual([...raw.data]);
    expect(await h.history.redo()).toEqual({ status: 'applied' });
    expect([...h.layers.get(layer.id)!.surface.ctx.getImageData(0, 0, 40, 40).data]).toEqual([...baked.data]);
    controller.dispose();
  });

  it('retains the last valid quad and cancels an in-flight bake without changing pixels or retaining reservations', async () => {
    const { h, controller, layer, session } = setup();
    controller.beginDistort(layer.id);
    controller.updateDistortCorners(quad);
    controller.updateDistortCorners([quad[0]!, quad[2]!, quad[1]!, quad[3]!]);
    expect(session()?.distort?.corners).toEqual(quad);
    controller.getDistortPreview();
    controller.apply();
    controller.cancel();
    expect(h.reservedBytes()).toBe(40 * 40 * 20);
    await vi.waitFor(() => expect(h.reservedBytes()).toBe(0));
    expect(h.committedEdits).toHaveLength(0);
    expect(h.layers.get(layer.id)!.surface.ctx.getImageData(2, 2, 1, 1).data).toEqual(
      new Uint8ClampedArray([255, 0, 0, 255])
    );
    controller.dispose();
  });
});
