import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';

import type { CanvasRasterLayerContractV2 } from './contracts';

import { documentFrom, layerContract } from './document-model/documentFixtures.testStub';
import { createCanvasEngine } from './engine';
import { createDomRasterBackend } from './render/raster';

it('frames and grabs transformed paint pixels before their new bounds finish saving', async () => {
  const canvas = new OffscreenCanvas(80, 60);
  canvas.getContext('2d')!.fillRect(0, 0, 80, 60);
  const original = await canvas.convertToBlob();
  const blobs = new Map([['original', original]]);
  let releaseUpload!: () => void;
  const pendingUpload = new Promise<void>((resolve) => {
    releaseUpload = resolve;
  });
  let sequence = 0;
  const upload = async (blob: Blob) => {
    await pendingUpload;
    const imageName = `saved-${++sequence}`;
    blobs.set(imageName, blob);
    const bitmap = await createImageBitmap(blob);
    const result = { imageName, width: bitmap.width, height: bitmap.height };
    bitmap.close();
    return result;
  };
  const store = createWorkbenchStore();
  const projectId = store.getState().activeProjectId;
  const paint: CanvasRasterLayerContractV2 = {
    ...layerContract('paint'),
    transform: { x: 20, y: 20, scaleX: 1, scaleY: 1, rotation: 0 },
    source: { type: 'paint', bitmap: { imageName: 'original', width: 80, height: 60 }, offset: { x: 0, y: 0 } },
  } as CanvasRasterLayerContractV2;
  store.commands.canvas.apply(projectId, { type: 'replaceCanvasDocument', document: documentFrom([paint], 'paint') });
  const engine = createCanvasEngine({
    projectId,
    mutationPort: createCanvasProjectMutationPort(store, projectId),
    backend: createDomRasterBackend(),
    imageResolver: (name) => Promise.resolve(blobs.get(name)!),
    uploadImage: upload,
    uploadIntermediateImage: upload,
    reportError: vi.fn(),
  }).engine;
  const screen = document.createElement('canvas'),
    overlay = document.createElement('canvas');
  for (const node of [screen, overlay]) {
    node.style.cssText = 'position:fixed;left:0;top:0;width:256px;height:256px';
    document.body.append(node);
  }
  const source = () => (engine.document.getDocument()!.stacks.raster[0]! as CanvasRasterLayerContractV2).source;
  const sessionRect = () => engine.interaction.get('transformSession')?.contentRect;
  const pixel = (x: number, y: number) => {
    const p = engine.viewport.getViewport().documentToScreen({ x, y });
    const ratio = screen.width / 256;
    return screen.getContext('2d')!.getImageData(Math.floor(p.x * ratio), Math.floor(p.y * ratio), 1, 1).data[3];
  };
  try {
    engine.surface.attach(screen, overlay);
    engine.interaction.set('checkerboard', false);
    engine.interaction.set('clipToBbox', false);
    await vi.waitFor(() => expect(pixel(25, 25)).toBe(255));
    engine.tools.setTool('transform');
    engine.layers.updateTransformSession({ x: 60, y: 40, scaleX: 1.5, scaleY: 0.75, rotation: 0 });
    engine.layers.applyTransform();
    expect(engine.interaction.get('transformSession')).toBeNull();
    await vi.waitFor(() => expect(pixel(110, 62)).toBe(255));
    expect(source()).toMatchObject({
      bitmap: { imageName: 'original', width: 80, height: 60 },
      offset: { x: 0, y: 0 },
    });
    store.commands.canvas.apply(projectId, { type: 'setCanvasSelectedLayer', id: null });
    store.commands.canvas.apply(projectId, { type: 'setCanvasSelectedLayer', id: 'paint' });
    engine.layers.beginTransform('paint');
    expect(sessionRect()).toEqual({ x: 60, y: 40, width: 120, height: 45 });
    await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    await page.screenshot({ path: '../../../artifacts/transform-bounds/reselected.png' });
    const fire = (type: string, x: number, y: number, buttons: number) => {
      const p = engine.viewport.getViewport().documentToScreen({ x, y });
      overlay.dispatchEvent(
        new PointerEvent(type, { bubbles: true, isPrimary: true, pointerId: 1, clientX: p.x, clientY: p.y, buttons })
      );
    };
    fire('pointerdown', 110, 62, 1);
    fire('pointermove', 126, 78, 1);
    fire('pointerup', 126, 78, 0);
    expect(engine.interaction.get('transformSession')?.transform).toEqual({
      x: 16,
      y: 16,
      scaleX: 1,
      scaleY: 1,
      rotation: 0,
    });
    engine.layers.cancelTransform();
    releaseUpload();
    await engine.lifecycle.flushPendingUploads();
    engine.layers.beginTransform('paint');
    expect(sessionRect()).toEqual({ x: 60, y: 40, width: 120, height: 45 });
    engine.layers.cancelTransform();
    await engine.history.undo();
    engine.layers.beginTransform('paint');
    expect(sessionRect()).toEqual({ x: 0, y: 0, width: 80, height: 60 });
    expect(engine.interaction.get('transformSession')?.transform).toEqual(paint.transform);
  } finally {
    releaseUpload();
    engine.lifecycle.dispose();
    screen.remove();
    overlay.remove();
  }
});
