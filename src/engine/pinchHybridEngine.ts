/**
 * PinchHybridEngine — Low-Latency Thumb & Index Tracker
 *
 * Modes:
 * - ai_only (default): 100% pure MediaPipe HandLandmarker (float16, single hand, 4 pruned points,
 *   off-thread Web Worker, zero optical flow drift!) smoothed with a crisp 1-Euro Filter.
 * - hybrid: AI anchor + 60 FPS pyramidal Lucas-Kanade optical flow between AI frames.
 * - flow_only: 0% AI optical flow with manual 2-tap placement.
 *
 * Uses a single oriented intermediate canvas so mirror + 0/90/180/270 rotation
 * stay 100% consistent across display, AI crop, optical flow, and pinch-to-draw.
 */

import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { SparsePinchFlowTracker } from './opticalFlowTracker';
import {
  SYNC_CADENCES,
  type CameraRotation,
  type DelegateChoice,
  type HybridTelemetry,
  type PinchSettings,
  type PinchState,
  type RoiBox,
  type TrackingMode,
} from './types';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const LOCAL_WASM_DIR = '/mp-wasm';
const FALLBACK_WASM_DIR = 'https://www.gstatic.com/mediapipe/tasks-vision/1.5.0';

const PRUNED_INDICES = [4, 8, 2, 5] as const;
const CROP_SIZE = 192;
const FLOW_W = 240;
const FLOW_H = 180;
const TWO_PI = Math.PI * 2;

export class PinchHybridEngine {
  public readonly flow: SparsePinchFlowTracker;
  private worker: Worker | null = null;
  private fallbackLandmarker: HandLandmarker | null = null;

  public ready = false;
  public runnerMode: 'Worker' | 'Main' | '—' = '—';
  public delegateActive: 'GPU' | 'CPU' | '—' = '—';

  // Reusable offscreen canvases (zero per-frame allocations)
  private orientedCanvas: HTMLCanvasElement;
  private orientedCtx: CanvasRenderingContext2D | null;
  private flowCanvas: HTMLCanvasElement;
  private flowCtx: CanvasRenderingContext2D | null;
  private cropCanvas: HTMLCanvasElement;
  private cropCtx: CanvasRenderingContext2D | null;

  // Pure AI 1-Euro Filter (4 pruned points, zero optical flow drift!)
  private aiRawX = new Float32Array(4);
  private aiRawY = new Float32Array(4);
  private aiOutX = new Float32Array(4);
  private aiOutY = new Float32Array(4);
  private aiDx = new Float32Array(4);
  private aiDy = new Float32Array(4);
  private aiHasLock = false;
  private aiFilterInit = false;

  // Async neural sync state
  private aiBusy = false;
  private lastAiFinishMs = 0;
  private lastAiDurationMs = 0;
  private aiCountWindow = 0;
  private aiTimerStart = performance.now();
  public aiFps = 0;
  private lastVideoTime = -1;
  private lastMainTs = 0;
  private consecutiveMisses = 0;
  private lastConfidence = 0;
  private activeRoi: RoiBox | null = null;
  private currentCropCoveragePct = 100;
  private lastSource: 'none' | 'ai' | 'flow' | 'manual' = 'none';
  private lastFlowMs = 0;
  private lastFbError = 0;
  private flowHealthy = false;
  private needsHardSnap = true;
  private lastMinConf = 0.45;
  private lastMode: TrackingMode = 'ai_only';

  public state: PinchState = {
    active: false,
    source: 'none',
    thumbTip: { x: 0.45, y: 0.55 },
    indexTip: { x: 0.55, y: 0.45 },
    thumbBase: { x: 0.42, y: 0.65 },
    indexBase: { x: 0.54, y: 0.6 },
    pinchDistance: 1,
    isPinching: false,
    confidence: 0,
    flowHealthy: false,
    fbErrorPx: 0,
    roi: null,
  };

  constructor() {
    this.flow = new SparsePinchFlowTracker(FLOW_W, FLOW_H);

    this.orientedCanvas = document.createElement('canvas');
    this.orientedCanvas.width = 320;
    this.orientedCanvas.height = 240;
    this.orientedCtx = this.orientedCanvas.getContext('2d');

    this.flowCanvas = document.createElement('canvas');
    this.flowCanvas.width = FLOW_W;
    this.flowCanvas.height = FLOW_H;
    this.flowCtx = this.flowCanvas.getContext('2d', { willReadFrequently: true });

    this.cropCanvas = document.createElement('canvas');
    this.cropCanvas.width = CROP_SIZE;
    this.cropCanvas.height = CROP_SIZE;
    this.cropCtx = this.cropCanvas.getContext('2d');
  }

  public async init(
    delegatePref: DelegateChoice,
    minConfidence: number,
    onProgress?: (msg: string) => void
  ): Promise<{ runner: 'Worker' | 'Main'; delegate: 'GPU' | 'CPU' }> {
    this.dispose();
    this.lastMinConf = minConfidence;

    const canTryWorker =
      typeof Worker !== 'undefined' && typeof createImageBitmap === 'function';

    if (canTryWorker) {
      try {
        const res = await this.initWorker(delegatePref, minConfidence, onProgress);
        this.runnerMode = 'Worker';
        this.delegateActive = res;
        this.ready = true;
        this.resetTracking();
        onProgress?.('');
        return { runner: 'Worker', delegate: res };
      } catch {
        if (this.worker) {
          this.worker.terminate();
          this.worker = null;
        }
      }
    }

    onProgress?.('جارٍ التحميل في الوضع المتوافق مع المتصفح...');
    const localUrl = `${window.location.origin}${LOCAL_WASM_DIR}`;
    const createMain = async (baseUrl: string, delegate: 'GPU' | 'CPU') => {
      const vision = await FilesetResolver.forVisionTasks(baseUrl, false);
      onProgress?.(
        delegate === 'GPU'
          ? 'تحميل نموذج FP16 المخفّف (GPU)...'
          : 'تحميل نموذج FP16 المخفّف (CPU)...'
      );
      return HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: minConfidence,
        minHandPresenceConfidence: Math.max(0.3, minConfidence - 0.08),
        minTrackingConfidence: Math.max(0.3, minConfidence - 0.08),
      });
    };

    const delegatesToTry: Array<'GPU' | 'CPU'> =
      delegatePref === 'CPU' ? ['CPU'] : ['GPU', 'CPU'];
    const basesToTry = [localUrl, FALLBACK_WASM_DIR];
    let chosenDelegate: 'GPU' | 'CPU' = 'CPU';
    let lastErr: unknown = null;

    outer: for (const base of basesToTry) {
      for (const del of delegatesToTry) {
        try {
          this.fallbackLandmarker = await createMain(base, del);
          chosenDelegate = del;
          break outer;
        } catch (err) {
          lastErr = err;
        }
      }
    }

    if (!this.fallbackLandmarker) {
      throw lastErr instanceof Error
        ? lastErr
        : new Error('تعذّر تحميل نموذج تتبع اليد.');
    }

    this.delegateActive = chosenDelegate;
    this.runnerMode = 'Main';
    this.ready = true;
    this.resetTracking();
    onProgress?.('');
    return { runner: 'Main', delegate: chosenDelegate };
  }

  private initWorker(
    delegatePref: DelegateChoice,
    minConfidence: number,
    onProgress?: (msg: string) => void
  ): Promise<'GPU' | 'CPU'> {
    return new Promise((resolve, reject) => {
      let settled = false;
      const worker = new Worker(new URL('./neuralWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker = worker;

      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error('Worker init timeout'));
        }
      }, 22000);

      worker.onerror = () => {
        clearTimeout(timer);
        if (!settled) {
          settled = true;
          reject(new Error('Worker failed to start'));
        }
      };

      worker.onmessage = (e) => {
        const msg = e.data;
        if (msg.type === 'progress') {
          onProgress?.(msg.message);
        } else if (msg.type === 'ready') {
          clearTimeout(timer);
          if (!settled) {
            settled = true;
            resolve(msg.delegate as 'GPU' | 'CPU');
          }
        } else if (msg.type === 'init_error') {
          clearTimeout(timer);
          if (!settled) {
            settled = true;
            reject(new Error(msg.message));
          }
        } else if (msg.type === 'result') {
          this.handleAiResult(
            msg.found,
            msg.coords ?? null,
            msg.score ?? 0,
            msg.ms ?? 0
          );
        }
      };

      worker.postMessage({
        type: 'init',
        delegate: delegatePref,
        minConfidence,
      });
    });
  }

  public updateMinConfidence(minConfidence: number): void {
    if (Math.abs(minConfidence - this.lastMinConf) < 0.02) return;
    this.lastMinConf = minConfidence;
    if (this.worker) {
      this.worker.postMessage({ type: 'config', minConfidence });
    } else if (this.fallbackLandmarker) {
      void this.fallbackLandmarker.setOptions({
        minHandDetectionConfidence: minConfidence,
        minHandPresenceConfidence: Math.max(0.3, minConfidence - 0.08),
        minTrackingConfidence: Math.max(0.3, minConfidence - 0.08),
      });
    }
  }

  public resetTracking(): void {
    this.flow.reset();
    this.aiHasLock = false;
    this.aiFilterInit = false;
    this.aiDx.fill(0);
    this.aiDy.fill(0);
    this.activeRoi = null;
    this.currentCropCoveragePct = 100;
    this.consecutiveMisses = 0;
    this.needsHardSnap = true;
    this.state.active = false;
    this.state.source = 'none';
    this.state.roi = null;
    this.aiBusy = false;
    this.lastVideoTime = -1;
  }

  public setManualPoints(thumb: { x: number; y: number }, index: { x: number; y: number }): void {
    const midX = (thumb.x + index.x) * 0.5;
    const midY = (thumb.y + index.y) * 0.5;
    const dist = Math.max(0.08, Math.hypot(thumb.x - index.x, thumb.y - index.y));
    const thumbBase = {
      x: Math.max(0.02, Math.min(0.98, thumb.x - dist * 0.2)),
      y: Math.max(0.02, Math.min(0.98, thumb.y + dist * 0.65)),
    };
    const indexBase = {
      x: Math.max(0.02, Math.min(0.98, midX + dist * 0.35)),
      y: Math.max(0.02, Math.min(0.98, midY + dist * 0.72)),
    };
    this.flow.applyAnchor([thumb, index, thumbBase, indexBase], 1.0);
    this.lastSource = 'manual';
    this.lastConfidence = 1;
    this.state.active = true;
    this.state.source = 'manual';
  }

  private drawOrientedFrame(
    video: HTMLVideoElement,
    mirror: boolean,
    rotation: CameraRotation
  ): void {
    const ctx = this.orientedCtx;
    if (!ctx) return;

    const vw = video.videoWidth || 320;
    const vh = video.videoHeight || 240;
    const rotated = rotation === 90 || rotation === 270;
    const targetW = rotated ? vh : vw;
    const targetH = rotated ? vw : vh;

    if (this.orientedCanvas.width !== targetW || this.orientedCanvas.height !== targetH) {
      this.orientedCanvas.width = targetW;
      this.orientedCanvas.height = targetH;
    }

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.translate(targetW * 0.5, targetH * 0.5);
    if (mirror) ctx.scale(-1, 1);
    if (rotation !== 0) ctx.rotate((rotation * Math.PI) / 180);
    ctx.drawImage(video, -vw * 0.5, -vh * 0.5, vw, vh);
    ctx.restore();
  }

  private handleAiResult(
    found: boolean,
    coords: Float32Array | null,
    score: number,
    ms: number
  ): void {
    this.aiBusy = false;
    this.lastAiFinishMs = performance.now();
    this.lastAiDurationMs = ms;
    this.aiCountWindow++;

    if (found && coords && coords.length === 8) {
      this.consecutiveMisses = 0;
      this.lastConfidence = score;
      for (let i = 0; i < 4; i++) {
        this.aiRawX[i] = coords[i * 2];
        this.aiRawY[i] = coords[i * 2 + 1];
      }
      this.aiHasLock = true;

      if (this.lastMode === 'hybrid') {
        const pts = [
          { x: coords[0], y: coords[1] },
          { x: coords[2], y: coords[3] },
          { x: coords[4], y: coords[5] },
          { x: coords[6], y: coords[7] },
        ];
        const blend = this.needsHardSnap || !this.flowHealthy ? 1.0 : 0.72;
        this.flow.applyAnchor(pts, blend);
      }

      this.needsHardSnap = false;
      this.lastSource = 'ai';
    } else {
      this.consecutiveMisses++;
      if (this.consecutiveMisses >= 2) {
        // Widen back to full frame so next AI pass finds hand anywhere immediately
        this.activeRoi = null;
        this.currentCropCoveragePct = 100;
      }
      if (this.consecutiveMisses >= 3) {
        this.aiHasLock = false;
        this.aiFilterInit = false;
        this.state.active = false;
        this.flow.initialized = false;
        this.needsHardSnap = true;
        this.lastSource = 'none';
      }
    }
  }

  private applyPureAiSmoothing(dtSec: number, smoothing: number): void {
    const safeDt = Math.max(0.008, Math.min(0.05, dtSec));
    const minCutoff = 2.0 + (1 - smoothing) * 8.0;
    const beta = 0.14 + (1 - smoothing) * 0.25;

    for (let i = 0; i < 4; i++) {
      const tx = this.aiRawX[i];
      const ty = this.aiRawY[i];
      if (!this.aiFilterInit) {
        this.aiOutX[i] = tx;
        this.aiOutY[i] = ty;
        this.aiDx[i] = 0;
        this.aiDy[i] = 0;
      } else {
        const dx = (tx - this.aiOutX[i]) / safeDt;
        const dy = (ty - this.aiOutY[i]) / safeDt;
        const dAlpha = 1 / (1 + 1 / (TWO_PI * 1.4 * safeDt));
        this.aiDx[i] += dAlpha * (dx - this.aiDx[i]);
        this.aiDy[i] += dAlpha * (dy - this.aiDy[i]);
        const cutoff = minCutoff + beta * Math.hypot(this.aiDx[i], this.aiDy[i]);
        const alpha = 1 / (1 + 1 / (TWO_PI * cutoff * safeDt));
        this.aiOutX[i] += alpha * (tx - this.aiOutX[i]);
        this.aiOutY[i] += alpha * (ty - this.aiOutY[i]);
      }
    }
    this.aiFilterInit = true;
  }

  private computeDynamicRoi(useCrop: boolean, mode: TrackingMode): RoiBox {
    const locked = mode === 'ai_only' ? this.aiHasLock : this.flow.initialized;
    if (!useCrop || !locked || this.consecutiveMisses >= 2) {
      this.currentCropCoveragePct = 100;
      return { x: 0, y: 0, w: 1, h: 1 };
    }

    const xs = mode === 'ai_only' ? this.aiOutX : this.flow.outX;
    const ys = mode === 'ai_only' ? this.aiOutY : this.flow.outY;

    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (let i = 0; i < 4; i++) {
      if (xs[i] < minX) minX = xs[i];
      if (xs[i] > maxX) maxX = xs[i];
      if (ys[i] < minY) minY = ys[i];
      if (ys[i] > maxY) maxY = ys[i];
    }

    const span = Math.max(maxX - minX, maxY - minY, 0.16);
    const padFactor = mode === 'ai_only' ? 2.8 : 2.55;
    const minBox = mode === 'ai_only' ? 0.42 : 0.32;
    const boxSize = Math.max(minBox, Math.min(0.92, span * padFactor));
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const rx = Math.max(0, Math.min(1 - boxSize, cx - boxSize * 0.5));
    const ry = Math.max(0, Math.min(1 - boxSize, cy - boxSize * 0.5));
    this.currentCropCoveragePct = Math.round(boxSize * boxSize * 100);
    return { x: rx, y: ry, w: boxSize, h: boxSize };
  }

  public tick(
    video: HTMLVideoElement,
    nowMs: number,
    dtSec: number,
    settings: PinchSettings
  ): PinchState {
    if (video.readyState < 2) return this.state;
    this.lastMode = settings.trackingMode;

    if (nowMs - this.aiTimerStart >= 500) {
      this.aiFps = Math.round(
        (this.aiCountWindow * 1000) / (nowMs - this.aiTimerStart)
      );
      this.aiCountWindow = 0;
      this.aiTimerStart = nowMs;
    }

    const videoMoved = video.currentTime !== this.lastVideoTime;
    if (videoMoved) {
      this.lastVideoTime = video.currentTime;
      this.drawOrientedFrame(video, settings.mirror, settings.rotation);
    }

    // --- PURE AI MODE (zero optical flow, zero drift!) ---
    if (settings.trackingMode === 'ai_only') {
      this.lastFlowMs = 0;
      if (this.ready && !this.aiBusy && videoMoved) {
        const roi = this.computeDynamicRoi(settings.useRoiCrop, 'ai_only');
        this.activeRoi = roi;
        this.dispatchNeuralCrop(nowMs, roi);
      }

      if (this.aiHasLock) {
        this.applyPureAiSmoothing(dtSec, settings.smoothing);
        const s = this.state;
        s.active = true;
        s.source = 'ai';
        s.thumbTip.x = this.aiOutX[0];
        s.thumbTip.y = this.aiOutY[0];
        s.indexTip.x = this.aiOutX[1];
        s.indexTip.y = this.aiOutY[1];
        s.thumbBase.x = this.aiOutX[2];
        s.thumbBase.y = this.aiOutY[2];
        s.indexBase.x = this.aiOutX[3];
        s.indexBase.y = this.aiOutY[3];

        const baseSpan = Math.max(
          0.045,
          Math.hypot(s.thumbBase.x - s.indexBase.x, s.thumbBase.y - s.indexBase.y)
        );
        const tipDist = Math.hypot(
          s.thumbTip.x - s.indexTip.x,
          s.thumbTip.y - s.indexTip.y
        );
        s.pinchDistance = tipDist / (baseSpan * 1.45);
        s.isPinching = s.pinchDistance < settings.pinchThreshold;
        s.confidence = this.lastConfidence;
        s.flowHealthy = true;
        s.fbErrorPx = 0;
        s.roi = this.activeRoi;
      } else {
        this.state.active = false;
        this.state.source = 'none';
        this.state.roi = this.activeRoi;
      }
      return this.state;
    }

    // --- HYBRID or FLOW_ONLY MODE ---
    if (videoMoved && this.flowCtx) {
      this.flowCtx.drawImage(this.orientedCanvas, 0, 0, FLOW_W, FLOW_H);
      const img = this.flowCtx.getImageData(0, 0, FLOW_W, FLOW_H);
      // Already oriented, so mirror = false
      this.flow.ingestFrame(img.data, false);

      if (this.flow.initialized) {
        const flowRes = this.flow.step(dtSec, settings.smoothing);
        this.flowHealthy = flowRes.healthy;
        this.lastFbError = flowRes.maxFbError;
        this.lastFlowMs = flowRes.elapsedMs;
        if (this.lastSource === 'ai') {
          this.lastSource = 'flow';
        }
      } else {
        this.lastFlowMs = 0;
        this.flowHealthy = false;
      }
    }

    if (settings.trackingMode === 'hybrid' && this.ready && !this.aiBusy) {
      const baseCooldown = SYNC_CADENCES[settings.cadence].cooldownMs;
      const cooldown =
        !this.flow.initialized || !this.flowHealthy
          ? Math.min(35, baseCooldown)
          : baseCooldown;

      if (videoMoved && nowMs - this.lastAiFinishMs >= cooldown) {
        const roi = this.computeDynamicRoi(settings.useRoiCrop, 'hybrid');
        this.activeRoi = roi;
        this.dispatchNeuralCrop(nowMs, roi);
      }
    }

    if (this.flow.initialized) {
      const s = this.state;
      s.active = true;
      s.source = this.lastSource;
      s.thumbTip.x = this.flow.outX[0];
      s.thumbTip.y = this.flow.outY[0];
      s.indexTip.x = this.flow.outX[1];
      s.indexTip.y = this.flow.outY[1];
      s.thumbBase.x = this.flow.outX[2];
      s.thumbBase.y = this.flow.outY[2];
      s.indexBase.x = this.flow.outX[3];
      s.indexBase.y = this.flow.outY[3];

      const baseSpan = Math.max(
        0.045,
        Math.hypot(s.thumbBase.x - s.indexBase.x, s.thumbBase.y - s.indexBase.y)
      );
      const tipDist = Math.hypot(
        s.thumbTip.x - s.indexTip.x,
        s.thumbTip.y - s.indexTip.y
      );
      s.pinchDistance = tipDist / (baseSpan * 1.45);
      s.isPinching = s.pinchDistance < settings.pinchThreshold;
      s.confidence = this.lastConfidence;
      s.flowHealthy = this.flowHealthy;
      s.fbErrorPx = this.lastFbError;
      s.roi = this.activeRoi;
    } else {
      this.state.active = false;
      this.state.source = 'none';
      this.state.roi = this.activeRoi;
    }

    return this.state;
  }

  private dispatchNeuralCrop(nowMs: number, roi: RoiBox): void {
    const cropCtx = this.cropCtx;
    if (!cropCtx) return;

    const sw = this.orientedCanvas.width || 320;
    const sh = this.orientedCanvas.height || 240;
    const srcX = roi.x * sw;
    const srcY = roi.y * sh;
    const srcW = roi.w * sw;
    const srcH = roi.h * sh;

    cropCtx.drawImage(
      this.orientedCanvas,
      srcX,
      srcY,
      srcW,
      srcH,
      0,
      0,
      CROP_SIZE,
      CROP_SIZE
    );

    if (this.runnerMode === 'Worker' && this.worker) {
      this.aiBusy = true;
      createImageBitmap(this.cropCanvas)
        .then((bitmap) => {
          if (!this.worker) {
            bitmap.close();
            this.aiBusy = false;
            return;
          }
          this.worker.postMessage(
            {
              type: 'infer',
              bitmap,
              timestampMs: nowMs,
              roiX: roi.x,
              roiY: roi.y,
              roiW: roi.w,
              roiH: roi.h,
              unmirror: false, // already oriented in orientedCanvas
            },
            [bitmap]
          );
        })
        .catch(() => {
          this.aiBusy = false;
        });
    } else if (this.fallbackLandmarker) {
      this.aiBusy = true;
      const t0 = performance.now();
      const ts = nowMs <= this.lastMainTs ? this.lastMainTs + 1 : nowMs;
      this.lastMainTs = ts;
      try {
        const res = this.fallbackLandmarker.detectForVideo(this.cropCanvas, ts);
        const ms = performance.now() - t0;
        if (res.landmarks && res.landmarks.length > 0) {
          const lms = res.landmarks[0];
          const coords = new Float32Array(8);
          for (let i = 0; i < 4; i++) {
            const lm = lms[PRUNED_INDICES[i]];
            coords[i * 2] = Math.max(0, Math.min(1, roi.x + lm.x * roi.w));
            coords[i * 2 + 1] = Math.max(0, Math.min(1, roi.y + lm.y * roi.h));
          }
          const score = res.handedness?.[0]?.[0]?.score ?? 0.9;
          this.handleAiResult(true, coords, score, ms);
        } else {
          this.handleAiResult(false, null, 0, ms);
        }
      } catch {
        this.handleAiResult(false, null, 0, performance.now() - t0);
      }
    }
  }

  public getTelemetry(renderFps: number, video: HTMLVideoElement | null): HybridTelemetry {
    return {
      renderFps,
      flowMs: this.lastFlowMs,
      aiFps: this.aiFps,
      aiMs: this.lastAiDurationMs,
      delegateActive: this.delegateActive,
      runnerMode: this.runnerMode,
      flowBytes: this.flow.byteLength,
      cropActive: this.currentCropCoveragePct < 99,
      cropCoveragePct: this.currentCropCoveragePct,
      inputWidth: video?.videoWidth || 320,
      inputHeight: video?.videoHeight || 240,
      aiBusy: this.aiBusy,
    };
  }

  public dispose(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'dispose' });
      this.worker.terminate();
      this.worker = null;
    }
    if (this.fallbackLandmarker) {
      this.fallbackLandmarker.close();
      this.fallbackLandmarker = null;
    }
    this.ready = false;
    this.runnerMode = '—';
    this.delegateActive = '—';
    this.aiBusy = false;
  }
}
