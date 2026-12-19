import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Crosshair,
  Eraser,
  FlipHorizontal2,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  SwitchCamera,
} from 'lucide-react';
import { PinchHybridEngine } from './engine/pinchHybridEngine';
import {
  CAMERA_RES_PRESETS,
  DEFAULT_PINCH_SETTINGS,
  SYNC_CADENCES,
  type CameraResPreset,
  type DelegateChoice,
  type HybridTelemetry,
  type PinchSettings,
  type PinchState,
  type SyncCadence,
  type TrackingMode,
} from './engine/types';
import { FrameTimeChart } from './components/FrameTimeChart';
import { ArchitectureView } from './components/ArchitectureView';
import { CodeExportView } from './components/CodeExportView';
import { TermuxCppView } from './components/TermuxCppView';

type ActiveTab = 'live' | 'architecture' | 'export' | 'termux';

interface PinchSnapshot {
  active: boolean;
  source: PinchState['source'];
  thumbX: number;
  thumbY: number;
  indexX: number;
  indexY: number;
  pinchPct: number;
  isPinching: boolean;
  fbError: number;
  flowHealthy: boolean;
}

const EMPTY_PINCH: PinchSnapshot = {
  active: false,
  source: 'none',
  thumbX: 0,
  thumbY: 0,
  indexX: 0,
  indexY: 0,
  pinchPct: 0,
  isPinching: false,
  fbError: 0,
  flowHealthy: false,
};

const INITIAL_TELEMETRY: HybridTelemetry = {
  renderFps: 0,
  flowMs: 0,
  aiFps: 0,
  aiMs: 0,
  delegateActive: '—',
  runnerMode: '—',
  flowBytes: 0,
  cropActive: false,
  cropCoveragePct: 100,
  inputWidth: 320,
  inputHeight: 240,
  aiBusy: false,
};

const SOURCE_LABELS: Record<PinchState['source'], string> = {
  none: 'بانتظار اليد',
  ai: 'ذكاء اصطناعي خالص',
  flow: 'تدفق بصري 60fps',
  manual: 'قفل يدوي',
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('live');
  const [cameraActive, setCameraActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [loadingMsg, setLoadingMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [paused, setPaused] = useState(false);
  const [hideVideo, setHideVideo] = useState(false);

  const [camRes, setCamRes] = useState<CameraResPreset>('low');
  const [delegateChoice, setDelegateChoice] = useState<DelegateChoice>('auto');
  const [settings, setSettings] = useState<PinchSettings>(DEFAULT_PINCH_SETTINGS);

  // Optional 2-click manual anchor placement for Flow-Only (0% AI) mode
  const [manualPickStep, setManualPickStep] = useState<0 | 1 | 2>(0);
  const pendingThumbRef = useRef<{ x: number; y: number } | null>(null);

  const [telemetry, setTelemetry] = useState<HybridTelemetry>(INITIAL_TELEMETRY);
  const [pinchSnap, setPinchSnap] = useState<PinchSnapshot>(EMPTY_PINCH);
  const [flowSamples, setFlowSamples] = useState<number[]>([]);
  const [aiSamples, setAiSamples] = useState<number[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const engineRef = useRef<PinchHybridEngine | null>(null);
  const prevDrawRef = useRef<{ x: number; y: number } | null>(null);

  const liveRef = useRef({
    cameraActive,
    paused,
    hideVideo,
    settings,
    activeTab,
  });

  useEffect(() => {
    liveRef.current = {
      cameraActive,
      paused,
      hideVideo,
      settings,
      activeTab,
    };
    engineRef.current?.updateMinConfidence(settings.minConfidence);
  }, [cameraActive, paused, hideVideo, settings, activeTab]);

  // Create engine once
  useEffect(() => {
    const engine = new PinchHybridEngine();
    engineRef.current = engine;
    setTelemetry((prev) => ({ ...prev, flowBytes: engine.flow.byteLength }));

    const drawC = document.createElement('canvas');
    drawC.width = 960;
    drawC.height = 720;
    drawCanvasRef.current = drawC;

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const clearDrawing = useCallback(() => {
    const c = drawCanvasRef.current;
    if (!c) return;
    c.getContext('2d')?.clearRect(0, 0, c.width, c.height);
    prevDrawRef.current = null;
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    engineRef.current?.resetTracking();
    prevDrawRef.current = null;
    setCameraActive(false);
    setLoading(false);
    setLoadingMsg('');
    setManualPickStep(0);
  }, []);

  const startCamera = useCallback(
    async (
      overrideRes?: CameraResPreset,
      overrideDelegate?: DelegateChoice,
      overrideMode?: TrackingMode,
      overrideFacing?: 'user' | 'environment'
    ) => {
      const targetRes = overrideRes ?? camRes;
      const targetDel = overrideDelegate ?? delegateChoice;
      const targetMode = overrideMode ?? settings.trackingMode;
      const targetFacing = overrideFacing ?? settings.facingMode;
      const spec = CAMERA_RES_PRESETS[targetRes];
      const engine = engineRef.current;
      if (!engine) return;

      setErrorMsg(null);
      setLoading(true);
      setActiveTab('live');

      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error('المتصفح لا يدعم الوصول إلى الكاميرا.');
        }

        if (streamRef.current) {
          streamRef.current.getTracks().forEach((t) => t.stop());
          streamRef.current = null;
        }

        setLoadingMsg('جارٍ فتح الكاميرا بالألوان الكاملة...');
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: targetFacing,
            width: { ideal: spec.width, max: spec.width + 160 },
            height: { ideal: spec.height, max: spec.height + 120 },
            frameRate: { ideal: 60, min: 24 },
          },
          audio: false,
        });
        streamRef.current = stream;

        const video = videoRef.current;
        if (!video) throw new Error('تعذّر تهيئة عنصر الفيديو.');
        video.srcObject = stream;
        await video.play();

        const needsAi = targetMode === 'ai_only' || targetMode === 'hybrid';
        const shouldLoadModel =
          needsAi &&
          (!engine.ready ||
            (overrideDelegate !== undefined &&
              overrideDelegate !== 'auto' &&
              engine.delegateActive !== overrideDelegate));

        if (shouldLoadModel) {
          await engine.init(targetDel, settings.minConfidence, (msg) =>
            setLoadingMsg(msg)
          );
        } else {
          engine.resetTracking();
        }

        setCameraActive(true);
        setPaused(false);
        setLoadingMsg('');
      } catch (err) {
        stopCamera();
        const msg = err instanceof Error ? err.message : String(err);
        if (msg.includes('Permission') || msg.includes('denied') || msg.includes('NotAllowed')) {
          setErrorMsg('تم رفض إذن الكاميرا. اسمح بها من إعدادات المتصفح ثم أعد المحاولة.');
        } else if (msg.includes('NotFound') || msg.includes('DevicesNotFound')) {
          setErrorMsg('لم يتم العثور على كاميرا متصلة بهذا الجهاز.');
        } else {
          setErrorMsg(`تعذّر التشغيل: ${msg}`);
        }
      } finally {
        setLoading(false);
      }
    },
    [camRes, delegateChoice, settings.facingMode, settings.minConfidence, settings.trackingMode, stopCamera]
  );

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  // Main 60 FPS Render & Sparse Optical Flow Loop (NEVER blocked by Worker AI!)
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();
    let lastUiTs = lastTs;
    let fpsFrames = 0;
    let fpsStart = lastTs;
    let currentRenderFps = 0;

    const flowRing = new Float32Array(72);
    let flowHead = 0;
    let flowCount = 0;

    const aiRing = new Float32Array(24);
    let aiHead = 0;
    let aiCount = 0;
    let lastRecordedAiMs = -1;

    const tick = (ts: number) => {
      rafId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;

      fpsFrames++;
      if (ts - fpsStart >= 500) {
        currentRenderFps = Math.round((fpsFrames * 1000) / (ts - fpsStart));
        fpsFrames = 0;
        fpsStart = ts;
      }

      const cfg = liveRef.current;
      const engine = engineRef.current;
      const video = videoRef.current;
      const canvas = displayCanvasRef.current;
      const drawCanvas = drawCanvasRef.current;

      if (!cfg.cameraActive || !engine || !video || video.readyState < 2) {
        return;
      }

      let state = engine.state;
      if (!cfg.paused) {
        state = engine.tick(video, ts, dt, cfg.settings);
        const fms = engine.getTelemetry(currentRenderFps, video).flowMs;
        if (fms > 0) {
          flowRing[flowHead] = fms;
          flowHead = (flowHead + 1) % flowRing.length;
          if (flowCount < flowRing.length) flowCount++;
        }
        const ams = engine.getTelemetry(currentRenderFps, video).aiMs;
        if (ams > 0 && ams !== lastRecordedAiMs) {
          lastRecordedAiMs = ams;
          aiRing[aiHead] = ams;
          aiHead = (aiHead + 1) % aiRing.length;
          if (aiCount < aiRing.length) aiCount++;
        }
      }

      // 60 FPS Pinch-to-Draw Ink
      if (drawCanvas && cfg.settings.showPinchDraw && !cfg.paused) {
        const dCtx = drawCanvas.getContext('2d');
        if (dCtx) {
          if (state.active && state.isPinching) {
            const mx = ((state.thumbTip.x + state.indexTip.x) * 0.5) * drawCanvas.width;
            const my = ((state.thumbTip.y + state.indexTip.y) * 0.5) * drawCanvas.height;
            const prev = prevDrawRef.current;
            if (prev && Math.hypot(mx - prev.x, my - prev.y) < 120) {
              dCtx.strokeStyle = '#06B6D4';
              dCtx.lineWidth = 4;
              dCtx.lineCap = 'round';
              dCtx.beginPath();
              dCtx.moveTo(prev.x, prev.y);
              dCtx.lineTo(mx, my);
              dCtx.stroke();
            }
            prevDrawRef.current = { x: mx, y: my };
          } else {
            prevDrawRef.current = null;
          }
        }
      }

      // Render display canvas
      if (cfg.activeTab === 'live' && canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const cw = canvas.width;
          const ch = canvas.height;

          if (!cfg.hideVideo) {
            const vw = video.videoWidth || cw;
            const vh = video.videoHeight || ch;
            const rot = cfg.settings.rotation;
            const rotated = rot === 90 || rot === 270;
            const srcW = rotated ? vh : vw;
            const srcH = rotated ? vw : vh;
            const drawScaleX = cw / srcW;
            const drawScaleY = ch / srcH;

            ctx.save();
            ctx.translate(cw * 0.5, ch * 0.5);
            if (cfg.settings.mirror) ctx.scale(-1, 1);
            ctx.scale(drawScaleX, drawScaleY);
            if (rot !== 0) ctx.rotate((rot * Math.PI) / 180);
            ctx.drawImage(video, -vw * 0.5, -vh * 0.5, vw, vh);
            ctx.restore();
          } else {
            ctx.fillStyle = '#070A0F';
            ctx.fillRect(0, 0, cw, ch);
            ctx.strokeStyle = 'rgba(30, 41, 59, 0.45)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(cw * 0.5, 0);
            ctx.lineTo(cw * 0.5, ch);
            ctx.moveTo(0, ch * 0.5);
            ctx.lineTo(cw, ch * 0.5);
            ctx.stroke();
          }

          // Composite persistent air-draw layer
          if (drawCanvas && cfg.settings.showPinchDraw) {
            ctx.drawImage(drawCanvas, 0, 0, cw, ch);
          }

          // Optional ROI crop box showing exact cropped area sent to off-thread Worker
          if (cfg.settings.showRoiBox && cfg.settings.trackingMode !== 'flow_only' && state.roi && state.roi.w < 0.99) {
            const rx = state.roi.x * cw;
            const ry = state.roi.y * ch;
            const rw = state.roi.w * cw;
            const rh = state.roi.h * ch;
            ctx.save();
            ctx.strokeStyle = 'rgba(6, 182, 212, 0.45)';
            ctx.lineWidth = 1;
            ctx.setLineDash([6, 5]);
            ctx.strokeRect(rx, ry, rw, rh);
            ctx.font = '500 10px "IBM Plex Mono", monospace';
            ctx.fillStyle = 'rgba(6, 182, 212, 0.85)';
            ctx.fillText(`AI ROI ${Math.round(state.roi.w * state.roi.h * 100)}%`, rx + 6, ry + 14);
            ctx.restore();
          }

          // Draw pruned 4-point Thumb + Index precision rig
          if (state.active) {
            const tx = state.thumbTip.x * cw;
            const ty = state.thumbTip.y * ch;
            const ix = state.indexTip.x * cw;
            const iy = state.indexTip.y * ch;
            const tbx = state.thumbBase.x * cw;
            const tby = state.thumbBase.y * ch;
            const ibx = state.indexBase.x * cw;
            const iby = state.indexBase.y * ch;

            // Subtle anatomical reference lines to bases
            ctx.save();
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(tbx, tby);
            ctx.lineTo(tx, ty);
            ctx.stroke();

            ctx.strokeStyle = 'rgba(6, 182, 212, 0.45)';
            ctx.beginPath();
            ctx.moveTo(ibx, iby);
            ctx.lineTo(ix, iy);
            ctx.stroke();

            // Base joints
            ctx.fillStyle = 'rgba(245, 158, 11, 0.7)';
            ctx.beginPath();
            ctx.arc(tbx, tby, 3, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = 'rgba(6, 182, 212, 0.7)';
            ctx.beginPath();
            ctx.arc(ibx, iby, 3, 0, Math.PI * 2);
            ctx.fill();

            // Live caliper pinch bridge
            const mx = (tx + ix) * 0.5;
            const my = (ty + iy) * 0.5;
            ctx.strokeStyle = state.isPinching ? '#10B981' : '#94A3B8';
            ctx.lineWidth = state.isPinching ? 3 : 1.5;
            ctx.setLineDash(state.isPinching ? [] : [4, 4]);
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(ix, iy);
            ctx.stroke();
            ctx.setLineDash([]);

            if (state.isPinching) {
              ctx.strokeStyle = '#10B981';
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.arc(mx, my, 12, 0, Math.PI * 2);
              ctx.stroke();
            }

            // Crisp distance label at midpoint
            const pinchPct = Math.min(100, Math.round(state.pinchDistance * 100));
            ctx.font = '600 11px "IBM Plex Mono", monospace';
            const badge = `${pinchPct}%`;
            const bw = ctx.measureText(badge).width;
            ctx.fillStyle = 'rgba(8, 11, 16, 0.88)';
            ctx.fillRect(mx - bw / 2 - 5, my - 24, bw + 10, 16);
            ctx.fillStyle = state.isPinching ? '#34D399' : '#E2E8F0';
            ctx.fillText(badge, mx - bw / 2, my - 12);

            // Thumb tip reticle (#4 — Amber)
            ctx.strokeStyle = '#F59E0B';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(tx, ty, 9, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = '#FEF3C7';
            ctx.beginPath();
            ctx.arc(tx, ty, 3.5, 0, Math.PI * 2);
            ctx.fill();

            // Index tip reticle (#8 — Cyan)
            ctx.strokeStyle = '#06B6D4';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(ix, iy, 9, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = '#CFFAFE';
            ctx.beginPath();
            ctx.arc(ix, iy, 3.5, 0, Math.PI * 2);
            ctx.fill();

            // Concise Arabic finger labels
            ctx.font = '600 12px "IBM Plex Sans Arabic", sans-serif';
            ctx.direction = 'rtl';
            ctx.textAlign = 'left';
            ctx.fillStyle = '#FCD34D';
            ctx.fillText('إبهام', tx + 13, ty + 4);
            ctx.fillStyle = '#67E8F9';
            ctx.fillText('سبابة', ix + 13, iy + 4);
            ctx.restore();
          }
        }
      }

      // Throttled UI state sync (~8 Hz)
      if (ts - lastUiTs >= 120) {
        lastUiTs = ts;
        const tel = engine.getTelemetry(currentRenderFps, video);
        setTelemetry(tel);

        setPinchSnap({
          active: state.active,
          source: state.source,
          thumbX: Math.round(state.thumbTip.x * 100),
          thumbY: Math.round(state.thumbTip.y * 100),
          indexX: Math.round(state.indexTip.x * 100),
          indexY: Math.round(state.indexTip.y * 100),
          pinchPct: Math.min(100, Math.round(state.pinchDistance * 100)),
          isPinching: state.isPinching,
          fbError: state.fbErrorPx,
          flowHealthy: state.flowHealthy,
        });

        const fArr: number[] = [];
        const fStart = (flowHead - flowCount + flowRing.length) % flowRing.length;
        for (let i = 0; i < flowCount; i++) fArr.push(flowRing[(fStart + i) % flowRing.length]);
        setFlowSamples(fArr);

        const aArr: number[] = [];
        const aStart = (aiHead - aiCount + aiRing.length) % aiRing.length;
        for (let i = 0; i < aiCount; i++) aArr.push(aiRing[(aStart + i) % aiRing.length]);
        setAiSamples(aArr);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  // Optional 2-click manual anchor for Flow-Only mode (0% AI CPU!)
  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (manualPickStep === 0 || !displayCanvasRef.current || !engineRef.current) return;
    const rect = displayCanvasRef.current.getBoundingClientRect();
    const nx = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height));

    if (manualPickStep === 1) {
      pendingThumbRef.current = { x: nx, y: ny };
      setManualPickStep(2);
    } else if (manualPickStep === 2 && pendingThumbRef.current) {
      engineRef.current.setManualPoints(pendingThumbRef.current, { x: nx, y: ny });
      pendingThumbRef.current = null;
      setManualPickStep(0);
    }
  };

  const handleModeSwitch = (mode: TrackingMode) => {
    setSettings((s) => ({ ...s, trackingMode: mode }));
    if ((mode === 'ai_only' || mode === 'hybrid') && cameraActive && !engineRef.current?.ready) {
      void startCamera(camRes, delegateChoice, mode);
    } else {
      engineRef.current?.resetTracking();
    }
  };

  const handleToggleFacing = () => {
    const nextFacing = settings.facingMode === 'user' ? 'environment' : 'user';
    const nextMirror = nextFacing === 'user';
    setSettings((s) => ({ ...s, facingMode: nextFacing, mirror: nextMirror }));
    if (cameraActive) {
      void startCamera(camRes, delegateChoice, settings.trackingMode, nextFacing);
    }
  };

  const handleRotate = () => {
    setSettings((s) => ({
      ...s,
      rotation: (((s.rotation + 90) % 360) as 0 | 90 | 180 | 270),
    }));
    engineRef.current?.resetTracking();
  };

  const fpsOk = telemetry.renderFps >= 50;

  return (
    <div className="min-h-screen flex flex-col bg-[#080B10] text-slate-100">
      <video ref={videoRef} playsInline muted className="hidden" />

      {/* Clean 3-zone header */}
      <header className="h-14 border-b border-slate-800/90 bg-[#0A0E14] px-4 md:px-6 flex items-center justify-between gap-6 shrink-0">
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('live');
          }}
          className="text-base font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0 font-mono"
          dir="ltr"
        >
          MicroHand
        </a>

        <nav className="flex items-center gap-4 md:gap-7 text-xs md:text-sm font-medium overflow-x-auto">
          <button
            onClick={() => setActiveTab('live')}
            className={`py-4 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'live'
                ? 'border-cyan-400 text-slate-100'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            السبابة والإبهام
          </button>
          <button
            onClick={() => setActiveTab('architecture')}
            className={`py-4 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'architecture'
                ? 'border-cyan-400 text-slate-100'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            تقنيات التخفيف
          </button>
          <button
            onClick={() => setActiveTab('export')}
            className={`py-4 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'export'
                ? 'border-cyan-400 text-slate-100'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            المقارنة والكود
          </button>
          <button
            onClick={() => setActiveTab('termux')}
            className={`py-4 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeTab === 'termux'
                ? 'border-cyan-400 text-slate-100'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
            dir="ltr"
          >
            Termux C++
          </button>
        </nav>

        <button
          onClick={() => (cameraActive ? stopCamera() : void startCamera())}
          disabled={loading}
          className={`flex items-center gap-2 px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
            cameraActive
              ? 'bg-rose-500/15 text-rose-300 border border-rose-500/40 hover:bg-rose-500/25'
              : 'bg-cyan-500 text-slate-950 hover:bg-cyan-400'
          } disabled:opacity-60`}
        >
          {cameraActive ? (
            <>
              <CameraOff className="w-3.5 h-3.5" />
              إيقاف الكاميرا
            </>
          ) : (
            <>
              <Camera className="w-3.5 h-3.5" />
              {loading ? 'جارٍ التحميل...' : 'تشغيل الكاميرا'}
            </>
          )}
        </button>
      </header>

      <main className="flex-1">
        {activeTab === 'architecture' ? (
          <ArchitectureView telemetry={telemetry} />
        ) : activeTab === 'export' ? (
          <CodeExportView telemetry={telemetry} />
        ) : activeTab === 'termux' ? (
          <TermuxCppView />
        ) : (
          <div className="max-w-[1520px] mx-auto px-4 md:px-6 py-4 md:py-5">
            {errorMsg && (
              <div className="mb-4 px-4 py-2.5 border border-rose-500/40 bg-rose-500/10 text-rose-200 text-xs flex items-center justify-between gap-4">
                <span>{errorMsg}</span>
                <button
                  onClick={() => setErrorMsg(null)}
                  className="text-rose-300 hover:text-white underline cursor-pointer shrink-0"
                >
                  إخفاء
                </button>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_320px] gap-4 items-start">
              {/* Main Viewport */}
              <div className="space-y-4 min-w-0">
                <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
                  <div className="flex items-center gap-2.5 flex-wrap">
                    <span className="text-slate-200 font-medium">
                      {cameraActive
                        ? SOURCE_LABELS[pinchSnap.source]
                        : 'تتبع مخفّف للسبابة والإبهام فقط (60 FPS)'}
                    </span>
                    {cameraActive && (
                      <>
                        <span aria-hidden="true" className="text-slate-700">·</span>
                        <span
                          className={`font-mono tabular-nums ${
                            fpsOk ? 'text-emerald-400' : 'text-amber-400'
                          }`}
                          dir="ltr"
                        >
                          {telemetry.renderFps} FPS
                        </span>
                        <span aria-hidden="true" className="text-slate-700">·</span>
                        <span className="font-mono text-cyan-300 tabular-nums" dir="ltr">
                          {telemetry.runnerMode} · {telemetry.delegateActive}
                        </span>
                        {telemetry.cropActive && (
                          <>
                            <span aria-hidden="true" className="text-slate-700">·</span>
                            <span className="font-mono text-amber-300 tabular-nums" dir="ltr">
                              ROI {telemetry.cropCoveragePct}%
                            </span>
                          </>
                        )}
                      </>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5 flex-wrap">
                    <button
                      onClick={() => setSettings((s) => ({ ...s, mirror: !s.mirror }))}
                      className={`flex items-center gap-1 px-2.5 py-1.5 border transition-colors cursor-pointer whitespace-nowrap ${
                        settings.mirror
                          ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-200'
                          : 'border-slate-800 bg-[#0D1219] text-slate-300 hover:border-slate-600'
                      }`}
                    >
                      <FlipHorizontal2 className="w-3 h-3" />
                      مرآة
                    </button>
                    <button
                      onClick={handleRotate}
                      className="flex items-center gap-1 px-2.5 py-1.5 border border-slate-800 bg-[#0D1219] text-slate-300 hover:border-slate-600 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      <RotateCw className="w-3 h-3" />
                      <span dir="ltr">{settings.rotation}°</span>
                    </button>
                    <button
                      onClick={handleToggleFacing}
                      className="flex items-center gap-1 px-2.5 py-1.5 border border-slate-800 bg-[#0D1219] text-slate-300 hover:border-slate-600 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      <SwitchCamera className="w-3 h-3" />
                      {settings.facingMode === 'user' ? 'أمامية' : 'خلفية'}
                    </button>
                    {cameraActive && settings.trackingMode === 'flow_only' && (
                      <button
                        onClick={() => {
                          pendingThumbRef.current = null;
                          setManualPickStep((s) => (s === 0 ? 1 : 0));
                        }}
                        className={`flex items-center gap-1.5 px-2.5 py-1.5 border transition-colors cursor-pointer whitespace-nowrap ${
                          manualPickStep !== 0
                            ? 'border-amber-400 bg-amber-500/20 text-amber-200'
                            : 'border-slate-800 bg-[#0D1219] text-slate-300 hover:border-slate-600'
                        }`}
                      >
                        <Crosshair className="w-3 h-3" />
                        {manualPickStep === 1
                          ? 'انقر فوق الإبهام'
                          : manualPickStep === 2
                          ? 'انقر فوق السبابة'
                          : 'تحديد يدوي'}
                      </button>
                    )}
                    <button
                      onClick={clearDrawing}
                      className="flex items-center gap-1.5 px-2.5 py-1.5 border border-slate-800 bg-[#0D1219] text-slate-300 hover:border-slate-600 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      <Eraser className="w-3 h-3" />
                      مسح
                    </button>
                    {cameraActive && (
                      <button
                        onClick={() => setPaused((p) => !p)}
                        className="flex items-center gap-1.5 px-2.5 py-1.5 border border-slate-800 bg-[#0D1219] text-slate-300 hover:border-slate-600 transition-colors cursor-pointer whitespace-nowrap"
                      >
                        {paused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
                        {paused ? 'متابعة' : 'إيقاف'}
                      </button>
                    )}
                  </div>
                </div>

                {/* Live Canvas */}
                <div className="relative bg-[#070A0F] border border-slate-800 overflow-hidden aspect-[4/3] max-h-[600px] w-full flex items-center justify-center">
                  <canvas
                    ref={displayCanvasRef}
                    width={800}
                    height={600}
                    onClick={handleCanvasClick}
                    className={`w-full h-full object-contain block ${
                      cameraActive ? 'opacity-100' : 'opacity-0'
                    } ${manualPickStep !== 0 ? 'cursor-crosshair' : 'cursor-default'}`}
                  />

                  {!cameraActive && !loading && (
                    <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center gap-5 bg-[#090D14]">
                      <div className="max-w-md space-y-2.5">
                        <h1 className="text-xl md:text-2xl font-semibold text-slate-100">
                          تتبع السبابة والإبهام بذكاء اصطناعي خالص
                        </h1>
                        <p className="text-xs md:text-sm text-slate-400 leading-relaxed">
                          كاميرا مباشرة بالألوان الكاملة وبدون تأخير، مع تحكم فوري بالمرآة والتدوير.
                          الوضع الافتراضي يعتمد على نموذج يد عصبي خالص (FP16 · يد واحدة · 4 نقاط فقط)
                          لأعلى دقة بدون انجراف التدفق البصري.
                        </p>
                      </div>

                      <div className="flex flex-wrap items-center justify-center gap-3">
                        <button
                          onClick={() => {
                            setSettings((s) => ({ ...s, trackingMode: 'ai_only' }));
                            void startCamera(camRes, delegateChoice, 'ai_only');
                          }}
                          className="flex items-center gap-2 px-6 py-3 text-sm font-semibold bg-cyan-500 text-slate-950 hover:bg-cyan-400 transition-colors cursor-pointer"
                        >
                          <Camera className="w-4 h-4" />
                          تشغيل الذكاء الاصطناعي الخالص
                        </button>
                      </div>
                    </div>
                  )}

                  {loading && (
                    <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#090D14]/95 px-6 text-center">
                      <div className="w-8 h-8 border-2 border-cyan-500/30 border-t-cyan-400 rounded-full animate-spin" />
                      <div className="text-sm font-medium text-slate-100">
                        {loadingMsg || 'جارٍ التجهيز...'}
                      </div>
                    </div>
                  )}

                  {manualPickStep !== 0 && (
                    <div className="pointer-events-none absolute top-3 inset-x-3 flex justify-center">
                      <span className="px-3 py-1.5 bg-[#080B10]/90 border border-amber-400/70 text-xs text-amber-200">
                        {manualPickStep === 1
                          ? 'الخطوة 1: انقر فوق طرف الإبهام لتثبيت التدفق البصري'
                          : 'الخطوة 2: انقر فوق طرف السبابة'}
                      </span>
                    </div>
                  )}
                </div>

                {/* Live Telemetry Strip */}
                <div className="grid grid-cols-2 sm:grid-cols-4 border border-slate-800 bg-[#0C1118] divide-y sm:divide-y-0 sm:divide-x sm:divide-x-reverse divide-slate-800">
                  <div className="p-3.5">
                    <div className="text-[11px] text-slate-400">معدل العرض والتدفق</div>
                    <div className="mt-1 flex items-baseline gap-1.5 font-mono tabular-nums" dir="ltr">
                      <span
                        className={`text-xl font-semibold ${
                          telemetry.renderFps === 0
                            ? 'text-slate-400'
                            : fpsOk
                            ? 'text-emerald-400'
                            : 'text-amber-400'
                        }`}
                      >
                        {telemetry.renderFps}
                      </span>
                      <span className="text-[11px] text-slate-500">FPS</span>
                    </div>
                  </div>
                  <div className="p-3.5">
                    <div className="text-[11px] text-slate-400">زمن التدفق البصري</div>
                    <div className="mt-1 flex items-baseline gap-1.5 font-mono tabular-nums" dir="ltr">
                      <span className="text-xl font-semibold text-emerald-400">
                        {telemetry.flowMs.toFixed(2)}
                      </span>
                      <span className="text-[11px] text-slate-500">ms</span>
                    </div>
                  </div>
                  <div className="p-3.5">
                    <div className="text-[11px] text-slate-400">مزامنة الذكاء (Worker)</div>
                    <div className="mt-1 flex items-baseline gap-1.5 font-mono tabular-nums" dir="ltr">
                      <span className="text-xl font-semibold text-cyan-400">
                        {settings.trackingMode === 'flow_only' ? '0' : telemetry.aiFps}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        Hz {telemetry.aiMs > 0 ? `(${Math.round(telemetry.aiMs)}ms)` : ''}
                      </span>
                    </div>
                  </div>
                  <div className="p-3.5">
                    <div className="text-[11px] text-slate-400">المسافة بين الإصبعين</div>
                    <div className="mt-1 flex items-baseline gap-1.5 font-mono tabular-nums" dir="ltr">
                      <span
                        className={`text-xl font-semibold ${
                          pinchSnap.isPinching ? 'text-emerald-400' : 'text-slate-100'
                        }`}
                      >
                        {pinchSnap.active ? pinchSnap.pinchPct : '—'}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {pinchSnap.isPinching ? 'PINCH' : '%'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Live Chart + Coordinates */}
                <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px] gap-4">
                  <div className="border border-slate-800 bg-[#0C1118] p-4">
                    <FrameTimeChart flowSamples={flowSamples} aiSamples={aiSamples} />
                  </div>

                  <div className="border border-slate-800 bg-[#0C1118] divide-y divide-slate-800 text-xs">
                    <div className="px-4 py-3 flex items-center justify-between">
                      <span className="text-cyan-400 font-semibold">السبابة (Index #8)</span>
                      <span className="font-mono text-slate-200 tabular-nums" dir="ltr">
                        {pinchSnap.active ? `${pinchSnap.indexX}%, ${pinchSnap.indexY}%` : '—'}
                      </span>
                    </div>
                    <div className="px-4 py-3 flex items-center justify-between">
                      <span className="text-amber-400 font-semibold">الإبهام (Thumb #4)</span>
                      <span className="font-mono text-slate-200 tabular-nums" dir="ltr">
                        {pinchSnap.active ? `${pinchSnap.thumbX}%, ${pinchSnap.thumbY}%` : '—'}
                      </span>
                    </div>
                    <div className="px-4 py-2.5 flex items-center justify-between text-[11px] text-slate-400">
                      <span>خطأ الاتساق البصري</span>
                      <span className="font-mono text-slate-300 tabular-nums" dir="ltr">
                        {pinchSnap.active ? `${pinchSnap.fbError.toFixed(2)} px` : '—'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Right Controls */}
              <aside className="border border-slate-800 bg-[#0C1118] divide-y divide-slate-800">
                {/* Tracking Mode */}
                <div className="p-4 space-y-2.5">
                  <div className="text-xs font-semibold text-slate-200">نمط التشغيل</div>
                  <div className="grid grid-cols-3 gap-1 p-1 bg-[#080B10] border border-slate-800">
                    <button
                      onClick={() => handleModeSwitch('ai_only')}
                      className={`py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
                        settings.trackingMode === 'ai_only'
                          ? 'bg-cyan-500/20 text-cyan-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      AI خالص
                    </button>
                    <button
                      onClick={() => handleModeSwitch('hybrid')}
                      className={`py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
                        settings.trackingMode === 'hybrid'
                          ? 'bg-amber-500/20 text-amber-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      هجين
                    </button>
                    <button
                      onClick={() => handleModeSwitch('flow_only')}
                      className={`py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
                        settings.trackingMode === 'flow_only'
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      تدفق فقط
                    </button>
                  </div>
                </div>

                {/* Sync Cadence */}
                {settings.trackingMode === 'hybrid' && (
                  <div className="p-4 space-y-2">
                    <div className="text-xs font-semibold text-slate-200">معدل تصحيح الذكاء</div>
                    <div className="space-y-1.5">
                      {(['ultra_eco', 'balanced', 'aggressive'] as SyncCadence[]).map((key) => {
                        const spec = SYNC_CADENCES[key];
                        const active = settings.cadence === key;
                        return (
                          <button
                            key={key}
                            onClick={() => setSettings((s) => ({ ...s, cadence: key }))}
                            className={`w-full px-3 py-2 text-right border transition-colors cursor-pointer flex items-center justify-between gap-2 ${
                              active
                                ? 'border-cyan-500/70 bg-cyan-500/10 text-slate-100'
                                : 'border-slate-800 bg-[#080B10] text-slate-400 hover:border-slate-700 hover:text-slate-200'
                            }`}
                          >
                            <span className="text-xs font-medium">{spec.label}</span>
                            <span className="text-[10px] text-slate-500 truncate">{spec.hint}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Camera Resolution & Delegate */}
                <div className="p-4 grid grid-cols-2 gap-3">
                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-slate-200">دقة الكاميرا</div>
                    <div className="grid grid-cols-2 gap-1 p-1 bg-[#080B10] border border-slate-800">
                      {(['low', 'medium'] as CameraResPreset[]).map((key) => (
                        <button
                          key={key}
                          onClick={() => {
                            setCamRes(key);
                            if (cameraActive) {
                              void startCamera(key, delegateChoice, settings.trackingMode);
                            }
                          }}
                          className={`py-1.5 text-[10px] font-mono transition-colors cursor-pointer ${
                            camRes === key
                              ? 'bg-slate-800 text-slate-100'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                          dir="ltr"
                        >
                          {CAMERA_RES_PRESETS[key].label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-slate-200">المعالجة</div>
                    <div className="grid grid-cols-3 gap-0.5 p-1 bg-[#080B10] border border-slate-800">
                      {(['auto', 'GPU', 'CPU'] as DelegateChoice[]).map((d) => (
                        <button
                          key={d}
                          onClick={() => {
                            setDelegateChoice(d);
                            if (cameraActive && settings.trackingMode !== 'flow_only') {
                              void startCamera(camRes, d, settings.trackingMode);
                            }
                          }}
                          className={`py-1.5 text-[10px] font-mono transition-colors cursor-pointer ${
                            delegateChoice === d
                              ? 'bg-slate-800 text-cyan-300'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {d === 'auto' ? 'آلي' : d}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Lightening toggles */}
                <div className="p-4 space-y-2.5">
                  <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                    <span>قص ديناميكي حول اليد (ROI)</span>
                    <input
                      type="checkbox"
                      checked={settings.useRoiCrop}
                      onChange={(e) =>
                        setSettings((s) => ({ ...s, useRoiCrop: e.target.checked }))
                      }
                      className="accent-cyan-400 w-3.5 h-3.5 cursor-pointer"
                    />
                  </label>
                  <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                    <span>إظهار مربع القص (ROI)</span>
                    <input
                      type="checkbox"
                      checked={settings.showRoiBox}
                      onChange={(e) =>
                        setSettings((s) => ({ ...s, showRoiBox: e.target.checked }))
                      }
                      className="accent-cyan-400 w-3.5 h-3.5 cursor-pointer"
                    />
                  </label>
                  <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                    <span>الرسم عند القرصة</span>
                    <input
                      type="checkbox"
                      checked={settings.showPinchDraw}
                      onChange={(e) =>
                        setSettings((s) => ({ ...s, showPinchDraw: e.target.checked }))
                      }
                      className="accent-cyan-400 w-3.5 h-3.5 cursor-pointer"
                    />
                  </label>
                  <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                    <span>إخفاء الفيديو (توفير GPU)</span>
                    <input
                      type="checkbox"
                      checked={hideVideo}
                      onChange={(e) => setHideVideo(e.target.checked)}
                      className="accent-cyan-400 w-3.5 h-3.5 cursor-pointer"
                    />
                  </label>
                </div>

                {/* Sliders */}
                <div className="p-4 space-y-3.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-200">الضبط الدقيق</span>
                    <button
                      onClick={() => setSettings(DEFAULT_PINCH_SETTINGS)}
                      className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200 cursor-pointer"
                    >
                      <RotateCcw className="w-3 h-3" />
                      افتراضي
                    </button>
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-400">التنعيم (1-Euro Filter)</span>
                      <span className="font-mono text-slate-200 tabular-nums" dir="ltr">
                        {Math.round(settings.smoothing * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="0.9"
                      step="0.02"
                      value={settings.smoothing}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          smoothing: parseFloat(e.target.value),
                        }))
                      }
                      className="w-full lab-slider"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-400">حساسية القرصة</span>
                      <span className="font-mono text-slate-200 tabular-nums" dir="ltr">
                        {Math.round(settings.pinchThreshold * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0.25"
                      max="0.75"
                      step="0.02"
                      value={settings.pinchThreshold}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          pinchThreshold: parseFloat(e.target.value),
                        }))
                      }
                      className="w-full lab-slider"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-400">عتبة ثقة النموذج</span>
                      <span className="font-mono text-slate-200 tabular-nums" dir="ltr">
                        {Math.round(settings.minConfidence * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min="0.25"
                      max="0.85"
                      step="0.05"
                      value={settings.minConfidence}
                      onChange={(e) =>
                        setSettings((s) => ({
                          ...s,
                          minConfidence: parseFloat(e.target.value),
                        }))
                      }
                      className="w-full lab-slider"
                    />
                  </div>
                </div>
              </aside>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
