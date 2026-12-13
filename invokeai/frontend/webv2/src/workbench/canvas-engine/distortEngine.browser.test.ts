import { documentFrom, layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createCanvasEngine } from '@workbench/canvas-operations/createCanvasEngine';
import { createCanvasProjectMutationPort } from '@workbench/canvasProjectMutationPort';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';

it('opens Distort through the attached engine, renders corner drags, applies/undoes and cancels on layer changes', async () => {
  const source = new OffscreenCanvas(40, 40);
  const context = source.getContext('2d')!;
  context.fillStyle = '#ff0000';
  context.fillRect(0, 0, 20, 40);
  context.fillStyle = '#0000ff';
  context.fillRect(20, 0, 20, 40);
  const blob = await source.convertToBlob();
  const image = (id: string, x: number) => ({
    ...layerContract(id),
    source: { type: 'image' as const, image: { imageName: id, width: 40, height: 40 } },
    transform: { x, y: 20, scaleX: 1, scaleY: 1, rotation: 0 },
  });
  const store = createWorkbenchStore();
  const projectId = store.getState().activeProjectId;
  store.commands.canvas.apply(projectId, {
    type: 'replaceCanvasDocument',
    document: documentFrom([image('first', 20), image('second', 100)], 'first'),
  });
  let releaseSecond!: () => void;
  const secondReady = new Promise<void>((resolve) => {
    releaseSecond = resolve;
  });
  const engine = createCanvasEngine({
    projectId,
    mutationPort: createCanvasProjectMutationPort(store, projectId),
    imageResolver: async (name) => {
      if (name === 'second') {
        await secondReady;
      }
      return blob;
    },
    ensureProjectOnServer: () => Promise.resolve(),
    reportError: vi.fn(),
  });
  const screen = document.createElement('canvas'),
    overlay = document.createElement('canvas');
  for (const canvas of [screen, overlay]) {
    canvas.width = canvas.height = 256;
    canvas.style.cssText = 'position:fixed;left:0;top:0;width:256px;height:256px';
    document.body.append(canvas);
  }
  try {
    engine.surface.attach(screen, overlay);
    engine.interaction.set('checkerboard', false);
    engine.interaction.set('clipToBbox', false);
    const view = engine.viewport.getViewport();
    const pixel = (x: number, y: number) => {
      const p = view.documentToScreen({ x, y });
      const ratio = screen.width / screen.getBoundingClientRect().width;
      return Array.from(
        screen.getContext('2d')!.getImageData(Math.floor(p.x * ratio), Math.floor(p.y * ratio), 1, 1).data
      );
    };
    await vi.waitFor(() => expect(pixel(24, 24)).toEqual([255, 0, 0, 255]));
    engine.tools.setTool('distort');
    await vi.waitFor(() => expect(engine.interaction.get('transformSession')?.distort).toBeDefined());
    const fire = (type: string, x: number, y: number, buttons: number) => {
      const p = view.documentToScreen({ x, y });
      overlay.dispatchEvent(
        new PointerEvent(type, { bubbles: true, isPrimary: true, pointerId: 1, clientX: p.x, clientY: p.y, buttons })
      );
    };
    fire('pointerdown', 20, 20, 1);
    fire('pointermove', 40, 20, 1);
    fire('pointerup', 40, 20, 0);
    await vi.waitFor(() => expect(pixel(24, 24)).toEqual([0, 0, 0, 0]));
    expect(pixel(50, 50)).toEqual([0, 0, 255, 255]);
    await page.screenshot({ path: '../../../artifacts/distort/attached-engine-preview.png' });
    engine.layers.applyTransform();
    await vi.waitFor(() => expect(engine.interaction.get('transformSession')).toBeNull());
    expect(pixel(24, 24)).toEqual([0, 0, 0, 0]);
    expect(pixel(50, 50)).toEqual([0, 0, 255, 255]);
    await engine.history.undo();
    await vi.waitFor(() => expect(pixel(24, 24)).toEqual([255, 0, 0, 255]));
    fire('pointerdown', 20, 20, 1);
    fire('pointermove', 40, 20, 1);
    fire('pointerup', 40, 20, 0);
    await vi.waitFor(() => expect(pixel(24, 24)).toEqual([0, 0, 0, 0]));
    store.commands.canvas.apply(projectId, { type: 'setCanvasSelectedLayer', id: 'second' });
    expect(engine.interaction.get('transformSession')).toBeNull();
    expect(engine.interaction.get('pendingTransformLayerId')).toBeNull();
    await vi.waitFor(() => expect(pixel(24, 24)).toEqual([255, 0, 0, 255]));
    releaseSecond();
    store.commands.canvas.apply(projectId, { type: 'setCanvasSelectedLayer', id: 'first' });
    expect(engine.interaction.get('transformSession')).toBeNull();
  } finally {
    releaseSecond();
    engine.lifecycle.dispose();
    screen.remove();
    overlay.remove();
  }
});
