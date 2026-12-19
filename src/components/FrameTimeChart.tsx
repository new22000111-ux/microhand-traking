import React from 'react';

interface FrameTimeChartProps {
  flowSamples: number[];
  aiSamples: number[];
}

export const FrameTimeChart: React.FC<FrameTimeChartProps> = ({
  flowSamples,
  aiSamples,
}) => {
  const width = 420;
  const height = 74;
  const padTop = 8;
  const padBottom = 16;
  const innerH = height - padTop - padBottom;

  const maxFlow = flowSamples.length > 0 ? Math.max(...flowSamples) : 0;
  const yMax = Math.max(2.5, Math.min(18, Math.max(maxFlow * 1.4, 3.0)));
  const avgFlow =
    flowSamples.length > 0
      ? flowSamples.reduce((a, b) => a + b, 0) / flowSamples.length
      : 0;
  const avgAi =
    aiSamples.length > 0
      ? aiSamples.reduce((a, b) => a + b, 0) / aiSamples.length
      : 0;

  let pathD = '';
  let areaD = '';
  if (flowSamples.length > 1) {
    const stepX = width / Math.max(1, flowSamples.length - 1);
    const pts: string[] = [];
    for (let i = 0; i < flowSamples.length; i++) {
      const x = i * stepX;
      const ratio = Math.min(1, flowSamples[i] / yMax);
      const y = padTop + innerH - ratio * innerH;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    pathD = `M ${pts.join(' L ')}`;
    areaD = `${pathD} L ${width},${padTop + innerH} L 0,${padTop + innerH} Z`;
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span className="font-medium text-slate-300">
          زمن التدفق البصري على الخيط الرئيسي (ms)
        </span>
        <div className="flex items-center gap-3 font-mono tabular-nums" dir="ltr">
          <span>
            flow <strong className="text-emerald-400">{avgFlow.toFixed(2)}ms</strong>
          </span>
          <span aria-hidden="true" className="text-slate-700">·</span>
          <span>
            worker AI <strong className="text-cyan-400">{avgAi > 0 ? `${avgAi.toFixed(0)}ms` : '—'}</strong>
          </span>
        </div>
      </div>

      <div className="relative w-full bg-[#090D14] border border-slate-800/90 overflow-hidden">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-[74px] block"
          preserveAspectRatio="none"
          aria-label="رسم زمن معالجة التدفق البصري بالملي ثانية"
        >
          <defs>
            <linearGradient id="flowFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#10B981" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#10B981" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          <line
            x1="0"
            y1={padTop + innerH * 0.5}
            x2={width}
            y2={padTop + innerH * 0.5}
            stroke="#1E293B"
            strokeWidth="1"
            strokeDasharray="2 4"
          />
          <line
            x1="0"
            y1={padTop + innerH}
            x2={width}
            y2={padTop + innerH}
            stroke="#1E293B"
            strokeWidth="1"
          />

          {areaD && <path d={areaD} fill="url(#flowFill)" />}
          {pathD && (
            <path
              d={pathD}
              fill="none"
              stroke="#10B981"
              strokeWidth="1.5"
              strokeLinejoin="round"
            />
          )}
        </svg>

        <div
          className="absolute inset-x-2 bottom-0.5 flex items-center justify-between text-[10px] font-mono text-slate-500 pointer-events-none"
          dir="ltr"
        >
          <span>0 ms</span>
          <span>60 FPS limit: 16.6 ms (AI runs off-thread)</span>
        </div>
      </div>
    </div>
  );
};
