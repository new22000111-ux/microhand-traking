/// <reference lib="webworker" />
/**
 * Off-Main-Thread Neural Anchor Worker
 * Runs MediaPipe HandLandmarker (float16 quantized, numHands=1) on tiny ROI crops
 * and returns ONLY 4 pruned points: [thumbTip(4), indexTip(8), thumbBase(2), indexBase(5)].
 *
 * Keeps the main UI thread & 60 FPS pyramidal optical flow completely unblocked
 * even when inference takes 80–200 ms on 2 GB RAM devices.
 */

import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const LOCAL_WASM_DIR = '/mp-wasm';
const FALLBACK_WASM_DIR = 'https://www.gstatic.com/mediapipe/tasks-vision/1.5.0';

const PRUNED_INDICES = [4, 8, 2, 5] as const;

type InitMsg = {
  type: 'init';
  delegate: 'auto' | 'GPU' | 'CPU';
  minConfidence: number;
};

type InferMsg = {
  type: 'infer';
  bitmap: ImageBitmap;
  timestampMs: number;
  roiX: number;
  roiY: number;
  roiW: number;
  roiH: number;
  unmirror?: boolean;
};

type ConfigMsg = {
  type: 'config';
  minConfidence: number;
};

type DisposeMsg = { type: 'dispose' };

type WorkerInMsg = InitMsg | InferMsg | ConfigMsg | DisposeMsg;

let landmarker: HandLandmarker | null = null;
let lastTs = 0;

self.onmessage = async (event: MessageEvent<WorkerInMsg>) => {
  const msg = event.data;

  if (msg.type === 'init') {
    try {
      if (landmarker) {
        landmarker.close();
        landmarker = null;
      }

      self.postMessage({ type: 'progress', message: 'تهيئة محرك WASM في خيط منفصل...' });
      const localUrl = `${self.location.origin}${LOCAL_WASM_DIR}`;
      const createWithBase = async (baseUrl: string, delegate: 'GPU' | 'CPU') => {
        // Module Web Worker requires the ES-module WASM loader variant (isModule = true)
        const vision = await FilesetResolver.forVisionTasks(baseUrl, true);
        self.postMessage({
          type: 'progress',
          message:
            delegate === 'GPU'
              ? 'تحميل نموذج FP16 المخفّف (يد واحدة · GPU)...'
              : 'تحميل نموذج FP16 المخفّف (يد واحدة · CPU)...',
        });
        return HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate },
          runningMode: 'VIDEO',
          numHands: 1,
          minHandDetectionConfidence: msg.minConfidence,
          minHandPresenceConfidence: Math.max(0.3, msg.minConfidence - 0.08),
          minTrackingConfidence: Math.max(0.3, msg.minConfidence - 0.08),
        });
      };

      const delegatesToTry: Array<'GPU' | 'CPU'> =
        msg.delegate === 'CPU' ? ['CPU'] : ['GPU', 'CPU'];
      const basesToTry = [localUrl, FALLBACK_WASM_DIR];
      let activeDelegate: 'GPU' | 'CPU' = 'CPU';
      let lastErr: unknown = null;

      outer: for (const base of basesToTry) {
        for (const del of delegatesToTry) {
          try {
            landmarker = await createWithBase(base, del);
            activeDelegate = del;
            break outer;
          } catch (err) {
            lastErr = err;
          }
        }
      }

      if (!landmarker) {
        throw lastErr instanceof Error
          ? lastErr
          : new Error('Failed to load MediaPipe HandLandmarker');
      }

      self.postMessage({ type: 'ready', delegate: activeDelegate });
    } catch (err) {
      self.postMessage({
        type: 'init_error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'config' && landmarker) {
    void landmarker.setOptions({
      minHandDetectionConfidence: msg.minConfidence,
      minHandPresenceConfidence: Math.max(0.3, msg.minConfidence - 0.08),
      minTrackingConfidence: Math.max(0.3, msg.minConfidence - 0.08),
    });
    return;
  }

  if (msg.type === 'dispose') {
    if (landmarker) {
      landmarker.close();
      landmarker = null;
    }
    return;
  }

  if (msg.type === 'infer') {
    const { bitmap, timestampMs, roiX, roiY, roiW, roiH } = msg;
    if (!landmarker) {
      bitmap.close();
      self.postMessage({ type: 'result', found: false, ms: 0 });
      return;
    }

    const t0 = performance.now();
    try {
      const ts = timestampMs <= lastTs ? lastTs + 1 : timestampMs;
      lastTs = ts;
      const res = landmarker.detectForVideo(bitmap, ts);
      const ms = performance.now() - t0;

      if (res.landmarks && res.landmarks.length > 0) {
        const lms = res.landmarks[0];
        const shouldFlipX = msg.unmirror ?? true;
        // Prune 21 landmarks down to ONLY 4 target points & map ROI back to display space
        const coords = new Float32Array(8);
        for (let i = 0; i < 4; i++) {
          const lm = lms[PRUNED_INDICES[i]];
          const lx = shouldFlipX ? 1 - lm.x : lm.x;
          coords[i * 2] = Math.max(0, Math.min(1, roiX + lx * roiW));
          coords[i * 2 + 1] = Math.max(0, Math.min(1, roiY + lm.y * roiH));
        }
        const score = res.handedness?.[0]?.[0]?.score ?? 0.9;
        self.postMessage(
          { type: 'result', found: true, coords, score, ms },
          [coords.buffer]
        );
      } else {
        self.postMessage({ type: 'result', found: false, ms });
      }
    } catch {
      self.postMessage({ type: 'result', found: false, ms: performance.now() - t0 });
    } finally {
      // Immediately free GPU/RAM backing store of transferred bitmap
      bitmap.close();
    }
  }
};
