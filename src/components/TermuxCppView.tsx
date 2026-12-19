import React, { useState } from 'react';
import { Check, Copy, Download, Terminal } from 'lucide-react';
import installScript from '../../native-cpp/install-termux.sh?raw';
import mainCpp from '../../native-cpp/src/main.cpp?raw';
import cmakeLists from '../../native-cpp/CMakeLists.txt?raw';

type FileKey = 'install' | 'main' | 'cmake';

const FILE_META: Record<FileKey, { name: string; content: string; mime: string }> = {
  install: {
    name: 'install-termux.sh',
    content: installScript,
    mime: 'text/x-shellscript;charset=utf-8',
  },
  main: {
    name: 'main.cpp',
    content: mainCpp,
    mime: 'text/x-c++src;charset=utf-8',
  },
  cmake: {
    name: 'CMakeLists.txt',
    content: cmakeLists,
    mime: 'text/plain;charset=utf-8',
  },
};

export const TermuxCppView: React.FC = () => {
  const [repoSlug, setRepoSlug] = useState('new22000111-ux/microhand-traking');
  const [branch, setBranch] = useState('main');
  const [selectedFile, setSelectedFile] = useState<FileKey>('install');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const cleanSlug = repoSlug.trim().replace(/^https?:\/\/github\.com\//i, '').replace(/\.git$/i, '') || 'new22000111-ux/microhand-traking';
  const cleanBranch = branch.trim() || 'main';
  const curlCmd = `curl -fsSL https://raw.githubusercontent.com/${cleanSlug}/${cleanBranch}/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/${cleanSlug}.git bash`;
  const camCmd = `pkg install -y ffmpeg && ffmpeg -loglevel error -fflags nobuffer -flags low_delay -probesize 32768 -analyzeduration 0 -i http://127.0.0.1:8080/video -vf "scale=240:180,format=rgb24" -f rawvideo - | ~/microhand-pinch/native-cpp/build/microhand_pinch --stdin-rgb 240 180 --web 8090`;

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Clipboard blocked
    }
  };

  const downloadFile = (key: FileKey) => {
    const meta = FILE_META[key];
    const blob = new Blob([meta.content], { type: meta.mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = meta.name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const activeMeta = FILE_META[selectedFile];

  return (
    <div className="max-w-5xl mx-auto px-4 md:px-8 py-8 space-y-8">
      <div className="border-b border-slate-800 pb-6">
        <h2 className="text-2xl font-semibold text-slate-100">
          نسخة C++17 الأصلية لـ Termux (بدون متصفح)
        </h2>
        <p className="mt-2 text-sm text-slate-400 max-w-2xl leading-relaxed">
          مجلد <span className="font-mono text-slate-200" dir="ltr">native-cpp/</span> موجود
          بالكامل داخل المستودع. ارفع التطبيق إلى GitHub ثم أدخل اسم مستخدمك واسم المستودع
          بالأسفل لتوليد أمر <span className="font-mono text-slate-200" dir="ltr">curl</span>{' '}
          الجاهز للتثبيت والتشغيل المباشر في Termux.
        </p>
      </div>

      {/* Interactive GitHub slug -> curl command builder */}
      <div className="border border-slate-800 bg-[#0C1118] p-5 space-y-4">
        <div className="grid sm:grid-cols-[minmax(0,1fr)_140px] gap-3">
          <div className="space-y-1.5">
            <label htmlFor="repo-slug" className="text-xs font-medium text-slate-300">
              مستودع GitHub (User/Repo)
            </label>
            <input
              id="repo-slug"
              type="text"
              value={repoSlug}
              onChange={(e) => setRepoSlug(e.target.value)}
              placeholder="username/microhand"
              className="w-full px-3 py-2 text-xs font-mono bg-[#080B10] border border-slate-700 text-slate-100 focus:border-cyan-400 focus:outline-none"
              dir="ltr"
            />
          </div>
          <div className="space-y-1.5">
            <label htmlFor="repo-branch" className="text-xs font-medium text-slate-300">
              الفرع (Branch)
            </label>
            <input
              id="repo-branch"
              type="text"
              value={branch}
              onChange={(e) => setBranch(e.target.value)}
              placeholder="main"
              className="w-full px-3 py-2 text-xs font-mono bg-[#080B10] border border-slate-700 text-slate-100 focus:border-cyan-400 focus:outline-none"
              dir="ltr"
            />
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-300 flex items-center gap-1.5 font-medium">
              <Terminal className="w-3.5 h-3.5 text-cyan-400" />
              أمر التثبيت والتشغيل المباشر في Termux
            </span>
            <button
              onClick={() => void copyText('curl', curlCmd)}
              className="flex items-center gap-1.5 px-3 py-1 text-[11px] bg-cyan-500 text-slate-950 font-semibold hover:bg-cyan-400 transition-colors cursor-pointer"
            >
              {copiedId === 'curl' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
              {copiedId === 'curl' ? 'تم النسخ' : 'نسخ الأمر'}
            </button>
          </div>
          <pre
            className="p-3.5 bg-[#070A0F] border border-slate-800 text-[11px] font-mono text-cyan-200 overflow-x-auto leading-relaxed"
            dir="ltr"
          >
            <code>{curlCmd}</code>
          </pre>
        </div>

        <div className="space-y-2 pt-2 border-t border-slate-800/80">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">
              تشغيل الكاميرا عبر تطبيق IP Webcam (بدون روت على أندرويد)
            </span>
            <button
              onClick={() => void copyText('cam', camCmd)}
              className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] border border-slate-700 text-slate-300 hover:border-slate-500 transition-colors cursor-pointer"
            >
              {copiedId === 'cam' ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              {copiedId === 'cam' ? 'تم' : 'نسخ'}
            </button>
          </div>
          <pre
            className="p-3 bg-[#070A0F] border border-slate-800 text-[11px] font-mono text-slate-300 overflow-x-auto"
            dir="ltr"
          >
            <code>{camCmd}</code>
          </pre>
        </div>
      </div>

      {/* Note about zero-dependency build & 2 GB RAM safety */}
      <div className="grid md:grid-cols-3 border border-slate-800 bg-[#0C1118] divide-y md:divide-y-0 md:divide-x md:divide-x-reverse divide-slate-800 text-xs">
        <div className="p-4 space-y-1">
          <div className="font-semibold text-slate-200">بدون OpenCV وبدون أخطاء حزم</div>
          <p className="text-slate-400 leading-relaxed">
            كود <span className="font-mono text-slate-200" dir="ltr">C++17</span> خالص يترجم مباشرة
            بـ <span className="font-mono text-slate-200" dir="ltr">clang++ -O3</span> وSIMD خلال
            ثانية واحدة تقريبًا على <span className="font-mono text-slate-200" dir="ltr">aarch64</span>.
          </p>
        </div>
        <div className="p-4 space-y-1">
          <div className="font-semibold text-slate-200">ماذا يثبّت السكريبت؟</div>
          <p className="text-slate-400 leading-relaxed">
            فقط <span className="font-mono text-slate-200" dir="ltr">clang · curl · git</span> — لا
            حاجة لـ <span className="font-mono text-slate-200" dir="ltr">x11-repo</span> ولا{' '}
            <span className="font-mono text-slate-200" dir="ltr">cmake</span> ولا تنزيلات ضخمة.
          </p>
        </div>
        <div className="p-4 space-y-1">
          <div className="font-semibold text-slate-200">ذاكرة 105.6 KB واختبار فوري</div>
          <p className="text-slate-400 leading-relaxed">
            يبدأ تلقائيًا بوضع <span className="font-mono text-slate-200" dir="ltr">--bench</span>{' '}
            لقياس سرعة الفريمات ودقة السبابة والإبهام على معالج هاتفك فور انتهاء الترجمة.
          </p>
        </div>
      </div>

      {/* File inspector & direct downloads */}
      <div className="border border-slate-800 bg-[#070A0F]">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 border-b border-slate-800 bg-[#0A0E14]">
          <div className="flex items-center gap-1" dir="ltr">
            {(['install', 'main', 'cmake'] as FileKey[]).map((key) => (
              <button
                key={key}
                onClick={() => setSelectedFile(key)}
                className={`px-3 py-1.5 text-xs font-mono transition-colors cursor-pointer ${
                  selectedFile === key
                    ? 'bg-slate-800 text-cyan-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {FILE_META[key].name}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => void copyText('file', activeMeta.content)}
              className="flex items-center gap-1.5 px-3 py-1.5 text-[11px] border border-slate-700 text-slate-300 hover:border-slate-500 transition-colors cursor-pointer"
            >
              {copiedId === 'file' ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              {copiedId === 'file' ? 'تم النسخ' : 'نسخ'}
            </button>
            <button
              onClick={() => downloadFile(selectedFile)}
              className="flex items-center gap-1.5 px-3 py-1.5 text-[11px] bg-slate-800 text-slate-100 hover:bg-slate-700 transition-colors cursor-pointer"
            >
              <Download className="w-3 h-3" />
              تنزيل
            </button>
          </div>
        </div>
        <pre
          className="p-4 text-[11px] leading-relaxed font-mono text-slate-300 overflow-x-auto max-h-[420px] overflow-y-auto"
          dir="ltr"
        >
          <code>{activeMeta.content}</code>
        </pre>
      </div>
    </div>
  );
};
