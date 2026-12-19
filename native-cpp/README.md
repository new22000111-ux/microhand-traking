# MicroHand Pinch C++17 (Termux / Linux)

نسخة **C++17 خالصة بدون أي مكتبات خارجية** (بدون OpenCV وبدون X11 وبدون CMake) لتتبع **السبابة (`#8`) والإبهام (`#4`)** فقط على أجهزة **2 جيجابايت رام** باستهلاك ~**108 KB** للذاكرة.

## التشغيل بأمر واحد في Termux

```bash
curl -fsSL https://raw.githubusercontent.com/new22000111-ux/microhand-traking/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/new22000111-ux/microhand-traking.git bash
```

يثبّت السكريبت فقط **`clang` · `curl` · `git`**، ثم يترجم `src/main.cpp` مباشرة بأعلام `-O3 -std=c++17 -march=armv8-a+simd` خلال ثانية واحدة ويشغّل اختبار الأداء `--bench`.

## التشغيل بالكاميرا على أندرويد (بدون روت)

1. ثبّت `ffmpeg` في Termux (اختياري للبث المباشر):
   ```bash
   pkg install -y ffmpeg
   ```
2. شغّل تطبيق **IP Webcam** وابدأ البث، ثم مرّر الإطارات الرمادية مباشرة للبرنامج:
   ```bash
   ffmpeg -loglevel quiet -i http://127.0.0.1:8080/video -vf "scale=240:180,hflip,format=gray" -f rawvideo - | ~/microhand-pinch/native-cpp/build/microhand_pinch --stdin-gray 240 180
   ```

## اختياري: تفعيل OpenCV في Termux

إذا أردت ربط OpenCV لاحقًا، فإن حزمة `opencv` في Termux توجد داخل مستودع **`x11-repo`** وليس المستودع الافتراضي:

```bash
pkg install -y x11-repo && pkg update -y && pkg install -y opencv
```
