# MicroHand Pinch C++ (Termux / Linux)

نسخة **C++17** خفيفة جدًا لتتبع **السبابة (`#8`) والإبهام (`#4`)** فقط على أجهزة **2 جيجابايت رام** بدون متصفح.

## التشغيل بأمر واحد في Termux (بعد رفع المستودع إلى GitHub)

استبدل `YOUR_USER/YOUR_REPO` باسم مستخدمك واسم المستودع:

```bash
curl -sSL https://raw.githubusercontent.com/YOUR_USER/YOUR_REPO/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/YOUR_USER/YOUR_REPO.git bash
```

## التشغيل بالكاميرا على أندرويد (بدون روت)

في Termux بدون روت لا يمكن فتح `/dev/video0` مباشرةً؛ استخدم أحد الخيارين:

1. تطبيق **IP Webcam** (أسرع خيار — يعطيك بث MJPEG محلي بسرعة عالية):
   ```bash
   ./build/microhand_pinch --source http://127.0.0.1:8080/video
   ```
2. اختبار الأداء المباشر على جهازك بدون كاميرا:
   ```bash
   ./build/microhand_pinch --bench --frames 600
   ```

## لماذا `-j2`؟
لحماية أجهزة **2 جيجابايت رام** من نفاد الذاكرة (OOM Kill) أثناء ترجمة Clang.
