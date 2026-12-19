export type TrackingMode = 'ai_only' | 'hybrid' | 'flow_only';

export type SyncCadence = 'aggressive' | 'balanced' | 'ultra_eco';

export type DelegateChoice = 'auto' | 'GPU' | 'CPU';

export type CameraResPreset = 'low' | 'medium';

export type CameraRotation = 0 | 90 | 180 | 270;

export interface CadenceSpec {
  id: SyncCadence;
  label: string;
  cooldownMs: number; // rest gap between neural anchor syncs (while optical flow runs at 60 FPS!)
  hint: string;
}

export const SYNC_CADENCES: Record<SyncCadence, CadenceSpec> = {
  ultra_eco: {
    id: 'ultra_eco',
    label: 'أخف ما يمكن (توفير أقصى)',
    cooldownMs: 280,
    hint: 'تصحيح AI خفيف + تدفق بصري 60fps',
  },
  balanced: {
    id: 'balanced',
    label: 'متوازن ذكي',
    cooldownMs: 110,
    hint: 'ثبات عالٍ و60fps حقيقية',
  },
  aggressive: {
    id: 'aggressive',
    label: 'مزامنة سريعة',
    cooldownMs: 20,
    hint: 'أسرع تصحيح للحركات المفاجئة',
  },
};

export interface CameraResSpec {
  id: CameraResPreset;
  label: string;
  width: number;
  height: number;
}

export const CAMERA_RES_PRESETS: Record<CameraResPreset, CameraResSpec> = {
  low: { id: 'low', label: '320×240', width: 320, height: 240 },
  medium: { id: 'medium', label: '480×360', width: 480, height: 360 },
};

export interface Point2D {
  x: number; // normalized 0..1 (display space)
  y: number; // normalized 0..1
}

export interface RoiBox {
  x: number; // normalized 0..1 (display space)
  y: number;
  w: number;
  h: number;
}

/**
 * Pruned 4-point output strictly for Thumb + Index tracking:
 * [0] thumbTip  (MediaPipe #4)
 * [1] indexTip  (MediaPipe #8)
 * [2] thumbBase (MediaPipe #2)
 * [3] indexBase (MediaPipe #5)
 */
export interface PinchState {
  active: boolean;
  source: 'none' | 'ai' | 'flow' | 'manual';
  thumbTip: Point2D;
  indexTip: Point2D;
  thumbBase: Point2D;
  indexBase: Point2D;
  pinchDistance: number; // ratio to palm scale (base distance)
  isPinching: boolean;
  confidence: number;
  flowHealthy: boolean;
  fbErrorPx: number;
  roi: RoiBox | null;
}

export interface HybridTelemetry {
  renderFps: number;
  flowMs: number;
  aiFps: number;
  aiMs: number;
  delegateActive: 'GPU' | 'CPU' | '—';
  runnerMode: 'Worker' | 'Main' | '—';
  flowBytes: number;
  cropActive: boolean;
  cropCoveragePct: number; // % of full frame sent to AI model (lower = faster!)
  inputWidth: number;
  inputHeight: number;
  aiBusy: boolean;
}

export interface PinchSettings {
  trackingMode: TrackingMode;
  cadence: SyncCadence;
  smoothing: number; // 0..1 (1-Euro filter)
  pinchThreshold: number; // 0.25..0.75
  useRoiCrop: boolean;
  showRoiBox: boolean;
  showPinchDraw: boolean;
  minConfidence: number; // 0.3..0.85
  facingMode: 'user' | 'environment';
  mirror: boolean;
  rotation: CameraRotation;
}

export const DEFAULT_PINCH_SETTINGS: PinchSettings = {
  trackingMode: 'ai_only',
  cadence: 'balanced',
  smoothing: 0.35,
  pinchThreshold: 0.46,
  useRoiCrop: true,
  showRoiBox: false,
  showPinchDraw: true,
  minConfidence: 0.45,
  facingMode: 'user',
  mirror: true,
  rotation: 0,
};
