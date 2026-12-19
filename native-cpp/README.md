# MicroHand Pinch C++17 (Termux / Linux)

نسخة **C++17 خالصة بدون أي مكتبات خارجية** (بدون OpenCV وبدون X11 وبدون CMake) لتتبع **السبابة (`#8`) والإبهام (`#4`)** فقط بذاكرة ~**105.6 KB**، مع **معاينة ملونة RGB24** عبر المتصفح (`http://127.0.0.1:8090`) وأزرار **مرآة وتدوير 90°** وتجاوز الإطارات القديمة لتقليل التأخير.

> **ملاحظة مهمة:** للحصول على **ذكاء اصطناعي خالص** (كشف تلقائي للسبابة والإبهام بدون لمس يدوي وبدون تأخير البث)، استخدم **واجهة الويب الرئيسية مباشرةً** من متصفح الهاتف (نمط `AI خالص` الافتراضي).

## التثبيت والتحديث بأمر واحد في Termux

```bash
curl -fsSL https://raw.githubusercontent.com/new22000111-ux/microhand-traking/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/new22000111-ux/microhand-traking.git bash
```

## التشغيل المباشر بالألوان الكاملة (IP Webcam + معاينة المتصفح)

```bash
ffmpeg -loglevel error -fflags nobuffer -flags low_delay -probesize 32768 -analyzeduration 0 -i http://127.0.0.1:8080/video -vf "scale=240:180,format=rgb24" -f rawvideo - | ~/microhand-pinch/native-cpp/build/microhand_pinch --stdin-rgb 240 180 --web 8090
```

ثم افتح `http://127.0.0.1:8090` واستخدم أزرار **«تدوير»** و**«مرآة»** لضبط اتجاه الكاميرا.
