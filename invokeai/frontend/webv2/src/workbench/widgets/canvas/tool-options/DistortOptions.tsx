import type { TransformSession } from '@workbench/canvas-engine/api';
import type { ToolFormProps, ToolPropertyForm } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { Flex, Stack, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { useCanvasDocumentEditingLocked, useTransformSession } from '@workbench/widgets/canvas/engineStoreHooks';
import {
  ApplyCancelBar,
  FormNumberField,
  useNumberCommit,
} from '@workbench/widgets/canvas/tool-presentation/FormControls';
import { PropertyControlRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

const CORNER_KEYS = ['topLeft', 'topRight', 'bottomRight', 'bottomLeft'] as const;

const CornerField = ({
  engine,
  distort,
  index,
  axis,
  disabled,
}: ToolFormProps & {
  distort: TransformSession['distort'];
  index: number;
  axis: 'x' | 'y';
  disabled: boolean;
}) => {
  const { t } = useTranslation();
  const commit = useCallback(
    (value: number) => {
      if (distort) {
        engine.layers.updateDistortCorners(
          distort.corners.map((point, i) => (i === index ? { ...point, [axis]: value } : point))
        );
      }
    },
    [axis, distort, engine, index]
  );
  const onCommit = useNumberCommit(commit);
  return (
    <FormNumberField
      aria-label={t('widgets.distort.cornerAxis', {
        corner: t(`widgets.transform.anchors.${CORNER_KEYS[index]}`),
        axis: axis.toUpperCase(),
      })}
      disabled={disabled}
      label={axis.toUpperCase()}
      value={distort ? String(Math.round(distort.corners[index]![axis] * 100) / 100) : ''}
      onValueCommit={onCommit}
    />
  );
};

const DistortCorners = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const session = useTransformSession(engine);
  const locked = useCanvasDocumentEditingLocked(engine);
  const distort = session?.distort;
  const disabled = !distort || locked || session?.processing === true;
  const reset = useCallback(() => {
    if (distort) {
      engine.layers.updateDistortCorners(distort.startCorners);
    }
  }, [distort, engine]);
  return (
    <Stack gap="2">
      <Text color="fg.muted">{t(distort ? 'widgets.distort.hint' : 'widgets.distort.unavailable')}</Text>
      {CORNER_KEYS.map((key, index) => (
        <PropertyControlRow key={key} label={t(`widgets.transform.anchors.${key}`)} labelWidth="6rem">
          <Flex gap="2">
            {(['x', 'y'] as const).map((axis) => (
              <CornerField key={axis} engine={engine} distort={distort} index={index} axis={axis} disabled={disabled} />
            ))}
          </Flex>
        </PropertyControlRow>
      ))}
      <Button disabled={disabled} variant="subtle" onClick={reset}>
        {t('common.reset')}
      </Button>
    </Stack>
  );
};

const DistortActions = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const session = useTransformSession(engine);
  const active = !!session?.distort;
  const apply = useCallback(() => engine.layers.applyTransform(), [engine]);
  const cancel = useCallback(() => engine.layers.cancelTransform(), [engine]);
  return (
    <ApplyCancelBar
      applyDisabled={!active || session?.processing === true}
      applyLoading={session?.processing}
      applyLabel={session?.applyFailed ? t('common.retry') : undefined}
      cancelDisabled={!active}
      onApply={apply}
      onCancel={cancel}
    >
      <Text color={session?.applyFailed ? 'fg.error' : 'fg.muted'} role="status">
        {session?.applyFailed ? t('widgets.distort.applyFailed') : ''}
      </Text>
    </ApplyCancelBar>
  );
};

export const distortForm: ToolPropertyForm = {
  id: 'distort',
  groups: [{ body: DistortCorners, id: 'distort-corners', labelKey: 'widgets.distort.corners' }],
  actions: DistortActions,
};
