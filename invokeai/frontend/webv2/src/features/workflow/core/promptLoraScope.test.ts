import { expect, it } from 'vitest';

import type { InvocationTemplates, WorkflowEdge, WorkflowInvocationNode } from './types';

import { createProjectGraph } from './document';
import { getPromptLoraScope } from './promptLoraScope';

const node = (id: string, type: string, values: Record<string, unknown> = {}): WorkflowInvocationNode => ({
  id,
  type: 'invocation',
  position: { x: 0, y: 0 },
  data: {
    inputs: Object.fromEntries(Object.entries(values).map(([name, value]) => [name, { name, label: '', value }])),
    isIntermediate: true,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    type,
    useCache: true,
    version: '1.0.0',
  },
});
const lora = (key: string) => ({ key, name: key, base: 'flux', hash: key, type: 'lora' });
const edge = (source: string, sourceHandle: string, target: string, targetHandle: string): WorkflowEdge => ({
  id: `${source}-${sourceHandle}-${target}-${targetHandle}`,
  type: 'default',
  source,
  sourceHandle,
  target,
  targetHandle,
});

it('scopes prompt triggers through canonical connector and collector edges and ignores inactive inline LoRAs', () => {
  const templates: InvocationTemplates = {
    loader: {
      type: 'loader',
      title: 'Loader',
      description: '',
      tags: [],
      category: 'test',
      version: '1.0.0',
      useCache: true,
      nodePack: 'invokeai',
      classification: 'stable',
      outputType: 'loader_output',
      outputs: {},
      inputs: {
        loras: {
          name: 'loras',
          title: 'LoRAs',
          description: '',
          type: { name: 'LoRAField', cardinality: 'SINGLE_OR_COLLECTION', batch: false },
          fieldKind: 'input',
          input: 'any',
          required: false,
          uiHidden: false,
          uiOrder: null,
          uiComponent: null,
          uiChoiceLabels: null,
          options: null,
          minimum: null,
          maximum: null,
          exclusiveMinimum: null,
          exclusiveMaximum: null,
          multipleOf: null,
          uiModelBase: ['flux'],
          uiModelFormat: null,
          uiModelType: null,
        },
      },
    },
  };
  const graph = {
    ...createProjectGraph('prompt-scope'),
    nodes: [
      node('selected', 'lora_selector', { lora: lora('connected-good'), weight: 1 }),
      node('zero', 'lora_selector', { lora: lora('zero-weight'), weight: 0 }),
      { id: 'connector', type: 'connector' as const, position: { x: 0, y: 0 }, data: { label: '' } },
      node('collector', 'collect'),
      node('loader', 'loader', { loras: [{ lora: lora('ignored-connected-fallback'), weight: 1 }] }),
      node('inline', 'loader', {
        loras: [
          { lora: lora('inline-good'), weight: 1 },
          { lora: lora('disabled'), weight: 1, isEnabled: false },
          { lora: lora('empty-weight'), weight: null },
        ],
      }),
      node('unselected', 'loader', { loras: [{ lora: lora('unselected'), weight: 1 }] }),
    ],
    edges: [
      edge('selected', 'lora', 'connector', 'in'),
      edge('connector', 'out', 'collector', 'item'),
      edge('zero', 'lora', 'collector', 'item'),
      edge('collector', 'collection', 'loader', 'loras'),
    ],
  };
  const scope = getPromptLoraScope(graph, templates, ['loader', 'inline']);
  expect({ ...scope, selectedLoraKeys: [...scope.selectedLoraKeys].sort() }).toEqual({
    bases: ['flux'],
    selectedLoraKeys: ['connected-good', 'inline-good'],
  });
});
