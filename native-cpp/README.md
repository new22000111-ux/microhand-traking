# MicroHand Pinch C++17 (Termux / Linux)

نسخة **C++17 خالصة بدون أي مكتبات خارجية** (بدون OpenCV وبدون X11 وبدون CMake) لتتبع **السبابة (`#8`) والإبهام (`#4`)** فقط على أجهزة **2 جيجابايت رام** باستهلاك ~**105.6 KB** للذاكرة، مع **معاينة مرئية مدمجة** عبر المتصفح (`http://127.0.0.1:8090`) أو داخل طرفية Termux (`--ascii`).

## التثبيت والتحديث بأمر واحد في Termux

```bash
curl -fsSL https://raw.githubusercontent.com/new22000111-ux/microhand-traking/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/new22000111-ux/microhand-traking.git bash
```

## 1. تجربة المعاينة المرئية فورًا (بدون كاميرا)

```bash
~/microhand-pinch/native-cpp/build/microhand_pinch --demo-web 8090
```

ثم افتح `http://127.0.0.1:8090` في متصفح هاتفك لرؤية التتبع الحي وزر **تثبيت النقطتين باللمس** و**رسم بالقرصة**.

## 2. التشغيل المباشر بالكاميرا (IP Webcam + معاينة المتصفح)

1. ثبّت `ffmpeg` في Termux (مرة واحدة):
   ```bash
   pkg install -y ffmpeg
   ```
2. شغّل تطبيق **IP Webcam** واضغط **Start server**، ثم شغّل:
   ```bash
   ffmpeg -loglevel error -fflags nobuffer -flags low_delay -i http://127.0.0.1:8080/video -vf "scale=240:180,hflip,format=gray" -f rawvideo - | ~/microhand-pinch/native-cpp/build/microhand_pinch --stdin-gray 240 180 --web 8090
   ```
3. افتح `http://127.0.0.1:8090` واضغط **تثبيت النقطتين باللمس** ثم المس طرف الإبهام ثم طرف السبابة لقفل التتبع عليهما بدقة (أو اضغط **تحديد بالحركة**).

## 3. معاينة ASCII مباشرة داخل Termux

```bash
ffmpeg -loglevel error -fflags nobuffer -flags low_delay -i http://127.0.0.1:8080/video -vf "scale=240:180,hflip,format=gray" -f rawvideo - | ~/microhand-pinch/native-cpp/build/microhand_pinch --stdin-gray 240 180 --ascii
```
