import React from 'react';
import type { HybridTelemetry } from '../engine/types';

interface ArchitectureViewProps {
  telemetry: HybridTelemetry;
}

export const ArchitectureView: React.FC<ArchitectureViewProps> = ({
  telemetry,
}) => {
  const flowKB = (telemetry.flowBytes / 1024).toFixed(0);

  const techniques = [
    {
      index: '01',
      title: 'تكميم الأوزان (FP16) وتخصيص يد واحدة',
      badge: 'حجم نصف + حوسبة أقل بـ 50%',
      detail:
        'يستخدم المحرك نموذج hand_landmarker المكمّم بدقة half-precision (float16) بدل float32، مع ضبط numHands = 1 لعدم إهدار نصف وقت المعالج على يد ثانية غير مطلوبة.',
    },
    {
      index: '02',
      title: 'تقليم المخرجات إلى 4 نقاط فقط (Output Pruning)',
      badge: 'من 21 نقطة → 4 نقاط فقط',
      detail:
        'بما أن هدفك هو السبابة والإبهام فقط، يتم إسقاط 17 مفصلًا وإرسال 8 أرقام Float32 فقط (32 بايت) لكل تصحيح: طرف الإبهام (#4)، طرف السبابة (#8)، قاعدتهما (#2 و #5) لقياس نسبة القرصة بثبات.',
    },
    {
      index: '03',
      title: 'قص منطقة الاهتمام الديناميكي (Dynamic ROI Crop)',
      badge: `يُرسل ${telemetry.cropCoveragePct}% من الصورة فقط`,
      detail:
        'بدل إرسال كامل إطار الكاميرا إلى الشبكة العصبية، يُقصّ مربع ضيّق بحجم 192×192 حول السبابة والإبهام فقط بعد أول قفل، ما يختصر حتى 70–88% من البكسلات ويحسّن الدقة من بعيد.',
    },
    {
      index: '04',
      title: 'فصل الشبكة داخل Web Worker مستقل (0ms تجميد)',
      badge: `الوضع النشط: ${telemetry.runnerMode}`,
      detail:
        'سبب نزول الفريمات إلى 5 سابقًا هو أن الشبكة العصبية كانت تحبس الخيط الرئيسي. الآن تعمل داخل Web Worker منفصل، فحتى لو احتاجت 150ms على هاتف ضعيف، تبقى الواجهة والتتبع بسرعة 60 فريم دون أي تجميد.',
    },
    {
      index: '05',
      title: 'تدفق بصري هرمي Lucas-Kanade على الخيط الرئيسي',
      badge: `${telemetry.flowMs.toFixed(2)} ms · ${flowKB} KB`,
      detail:
        'يتتبع حركة البكسلات الدقيقة حول السبابة والإبهام في كل إطار بسرعة أقل من نصف مللي ثانية مع فحص اتساق ذهاب-وعودة (Forward-Backward Check) ومرشح 1-Euro Filter لإزالة الاهتزاز.',
    },
  ];

  return (
    <div className="max-w-5xl mx-auto px-4 md:px-8 py-8 space-y-8">
      <div className="border-b border-slate-800 pb-6">
        <h2 className="text-2xl font-semibold text-slate-100">
          كيف رفعنا الأداء من 5 فريم إلى 60 فريم للسبابة والإبهام؟
        </h2>
        <p className="mt-2 text-sm text-slate-400 max-w-2xl leading-relaxed">
          ملاحظة تقنية مهمة: Google لا توفّر حزمة <span className="font-mono text-slate-200" dir="ltr">.task</span>{' '}
          مكمّمة بـ INT8 رسميًا للمتصفح (المتوفر رسميًا هو <span className="font-mono text-slate-200" dir="ltr">FP16</span>).
          لذلك طبقنا 5 تقنيات تخفيف حقيقية على مستوى المعمارية جعلت تتبع السبابة والإبهام
          يعمل بسلاسة فائقة دون حبس المتصفح.
        </p>
      </div>

      {/* Live readout strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 border border-slate-800 bg-[#0D1219] divide-y lg:divide-y-0 lg:divide-x lg:divide-x-reverse divide-slate-800">
        <div className="p-5">
          <div className="text-xs text-slate-400">معدل تتبع التدفق البصري</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold text-emerald-400 tabular-nums" dir="ltr">
            {telemetry.renderFps} <span className="text-xs text-slate-400 font-normal">FPS</span>
          </div>
          <div className="mt-1 text-xs text-slate-500">لا يتأثر ببطء الشبكة</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-400">زمن التدفق لكل إطار</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold text-cyan-400 tabular-nums" dir="ltr">
            {telemetry.flowMs.toFixed(2)} <span className="text-xs text-slate-400 font-normal">ms</span>
          </div>
          <div className="mt-1 text-xs text-slate-500">هدف 60fps = 16.6ms</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-400">ذاكرة التدفق البصري</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold text-slate-100 tabular-nums" dir="ltr">
            {flowKB} <span className="text-xs text-slate-400 font-normal">KB</span>
          </div>
          <div className="mt-1 text-xs text-slate-500">مصفوفات محجوزة مسبقًا</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-400">حجم قص الصورة للذكاء</div>
          <div className="mt-1.5 font-mono text-2xl font-semibold text-amber-400 tabular-nums" dir="ltr">
            {telemetry.cropCoveragePct}<span className="text-xs text-slate-400 font-normal">%</span>
          </div>
          <div className="mt-1 text-xs text-slate-500">من كامل إطار الكاميرا</div>
        </div>
      </div>

      {/* 5 Techniques list */}
      <div className="border border-slate-800 divide-y divide-slate-800 bg-[#0C1118]">
        {techniques.map((t) => (
          <div key={t.index} className="p-5 flex flex-col md:flex-row md:items-start gap-4">
            <div className="flex items-baseline gap-3 md:w-80 shrink-0">
              <span className="font-mono text-xs text-slate-500">{t.index}.</span>
              <span className="text-sm font-semibold text-slate-100">{t.title}</span>
            </div>
            <p className="flex-1 text-xs text-slate-400 leading-relaxed">{t.detail}</p>
            <div className="font-mono text-[11px] text-cyan-300 md:w-48 md:text-left shrink-0">
              {t.badge}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
