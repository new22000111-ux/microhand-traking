// MicroHand Pinch — Zero-Dependency Pure C++17 Thumb & Index Tracker (Termux / Linux)
//
// Targets 60+ FPS on 2 GB RAM ARM64 devices with ~108 KB tracking RAM.
// Default build requires NO OpenCV, NO X11, and NO CMake — compiles in ~1s with clang++.
//
// Pipeline:
//   - Pre-allocated 2-level grayscale pyramid (240x180 fine + 120x90 coarse)
//   - Zero-copy pointer swap per frame (zero heap allocations in hot loop)
//   - 2-level pyramidal Lucas-Kanade sparse optical flow on 4 points:
//     [0: ThumbTip #4, 1: IndexTip #8, 2: ThumbBase #2, 3: IndexBase #5]
//   - Forward-Backward consistency check (rejects drift & occlusion)
//   - 1-Euro Filter smoothing (stable at rest, snappy on fast motion)
//
// Modes:
//   ./microhand_pinch --bench [--frames 600]
//   ffmpeg -i http://127.0.0.1:8080/video -vf "scale=240:180,hflip,format=gray" -f rawvideo - | ./microhand_pinch --stdin-gray 240 180
//
// Optional OpenCV camera/GUI mode: compile with -DUSE_OPENCV=1 (requires x11-repo + opencv on Termux).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef USE_OPENCV
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#endif

namespace {

constexpr float kTwoPi = 6.283185307179586f;
constexpr int kWorkW = 240;
constexpr int kWorkH = 180;
constexpr int kPointCount = 4; // 0: ThumbTip(#4), 1: IndexTip(#8), 2: ThumbBase(#2), 3: IndexBase(#5)

struct Vec2 {
  float x = 0.f;
  float y = 0.f;
};

struct FlowResult {
  bool healthy = false;
  float maxFbError = 0.f;
};

class SparsePinchFlowTracker {
public:
  const int w0;
  const int h0;
  const int w1;
  const int h1;

  std::array<float, kPointCount> rawX{};
  std::array<float, kPointCount> rawY{};
  std::array<float, kPointCount> outX{};
  std::array<float, kPointCount> outY{};
  std::array<float, kPointCount> pointError{};
  bool initialized = false;

  SparsePinchFlowTracker(int fineW = kWorkW, int fineH = kWorkH)
      : w0(fineW),
        h0(fineH),
        w1(fineW >> 1),
        h1(fineH >> 1),
        prev0_(static_cast<size_t>(fineW * fineH), 0),
        curr0_(static_cast<size_t>(fineW * fineH), 0),
        prev1_(static_cast<size_t>((fineW >> 1) * (fineH >> 1)), 0),
        curr1_(static_cast<size_t>((fineW >> 1) * (fineH >> 1)), 0) {}

  size_t bufferBytes() const {
    return prev0_.size() + curr0_.size() + prev1_.size() + curr1_.size() +
           sizeof(rawX) + sizeof(rawY) + sizeof(outX) + sizeof(outY) +
           sizeof(dX_) + sizeof(dY_) + sizeof(pointError);
  }

  void reset() {
    hasPrev_ = false;
    initialized = false;
    filterInit_ = false;
    dX_.fill(0.f);
    dY_.fill(0.f);
    pointError.fill(0.f);
  }

  void applyAnchor(const std::array<Vec2, kPointCount>& ptsNorm, float blend = 1.0f) {
    const float useBlend = initialized ? blend : 1.0f;
    for (int i = 0; i < kPointCount; ++i) {
      const float tx = std::clamp(ptsNorm[i].x, 0.01f, 0.99f);
      const float ty = std::clamp(ptsNorm[i].y, 0.01f, 0.99f);
      rawX[i] = rawX[i] + (tx - rawX[i]) * useBlend;
      rawY[i] = rawY[i] + (ty - rawY[i]) * useBlend;
      if (!initialized) {
        outX[i] = tx;
        outY[i] = ty;
        dX_[i] = 0.f;
        dY_[i] = 0.f;
      }
      pointError[i] = 0.f;
    }
    initialized = true;
  }

  void autoSeedDefault() {
    applyAnchor({
        Vec2{0.42f, 0.54f}, // Thumb tip (#4)
        Vec2{0.56f, 0.40f}, // Index tip (#8)
        Vec2{0.39f, 0.68f}, // Thumb base (#2)
        Vec2{0.53f, 0.60f}, // Index base (#5)
    });
  }

  // Zero-copy swap + 2x2 box downsample for coarse pyramid level
  void ingestGray(const uint8_t* gray, int srcW, int srcH, bool mirror = false) {
    prev0_.swap(curr0_);
    prev1_.swap(curr1_);

    if (srcW == w0 && srcH == h0 && !mirror) {
      std::memcpy(curr0_.data(), gray, static_cast<size_t>(w0 * h0));
    } else {
      for (int y = 0; y < h0; ++y) {
        const int sy = (y * srcH) / h0;
        const uint8_t* srcRow = gray + sy * srcW;
        uint8_t* dstRow = curr0_.data() + y * w0;
        for (int x = 0; x < w0; ++x) {
          const int mx = mirror ? (w0 - 1 - x) : x;
          const int sx = (mx * srcW) / w0;
          dstRow[x] = srcRow[sx];
        }
      }
    }

    buildCoarsePyramid();
    hasPrev_ = true;
  }

  // Direct write access for synthetic benchmark (avoids extra memcpy)
  uint8_t* beginNextFrame() {
    prev0_.swap(curr0_);
    prev1_.swap(curr1_);
    return curr0_.data();
  }

  void commitNextFrame() {
    buildCoarsePyramid();
    hasPrev_ = true;
  }

  FlowResult step(float dtSec, float smoothing = 0.45f) {
    if (!initialized || !hasPrev_) {
      return {false, 99.f};
    }

    const float safeDt = std::clamp(dtSec, 0.008f, 0.05f);
    const float minCutoff = 1.6f + (1.f - smoothing) * 6.0f;
    const float beta = 0.09f + (1.f - smoothing) * 0.16f;

    float maxErr = 0.f;
    int healthyCount = 0;

    for (int i = 0; i < kPointCount; ++i) {
      const float px0 = rawX[i] * static_cast<float>(w0);
      const float py0 = rawY[i] * static_cast<float>(h0);

      // Coarse pyramid guess (level 1, half resolution)
      Vec2 c1{};
      const bool ok1 = lkTrackLevel(
          prev1_.data(), curr1_.data(), w1, h1,
          px0 * 0.5f, py0 * 0.5f, 0.f, 0.f, 4, 4, c1);
      const float initDx = ok1 ? (c1.x * 2.f - px0) : 0.f;
      const float initDy = ok1 ? (c1.y * 2.f - py0) : 0.f;

      // Fine forward pass (level 0)
      Vec2 nextPt{};
      const bool okFwd = lkTrackLevel(
          prev0_.data(), curr0_.data(), w0, h0,
          px0, py0, initDx, initDy, 5, 4, nextPt);

      // Fine backward consistency verification pass
      float fbErr = 99.f;
      if (okFwd) {
        Vec2 backPt{};
        const bool okBwd = lkTrackLevel(
            curr0_.data(), prev0_.data(), w0, h0,
            nextPt.x, nextPt.y, px0 - nextPt.x, py0 - nextPt.y, 5, 3, backPt);
        if (okBwd) {
          fbErr = std::hypot(backPt.x - px0, backPt.y - py0);
        }
      }

      pointError[i] = fbErr;
      if (fbErr > maxErr) maxErr = fbErr;

      if (okFwd && fbErr < 2.8f) {
        rawX[i] = std::clamp(nextPt.x / static_cast<float>(w0), 0.01f, 0.99f);
        rawY[i] = std::clamp(nextPt.y / static_cast<float>(h0), 0.01f, 0.99f);
        ++healthyCount;
      }

      // 1-Euro Filter smoothing
      const float tx = rawX[i];
      const float ty = rawY[i];
      if (!filterInit_) {
        outX[i] = tx;
        outY[i] = ty;
        dX_[i] = 0.f;
        dY_[i] = 0.f;
      } else {
        const float dx = (tx - outX[i]) / safeDt;
        const float dy = (ty - outY[i]) / safeDt;
        const float dAlpha = 1.f / (1.f + 1.f / (kTwoPi * 1.2f * safeDt));
        dX_[i] += dAlpha * (dx - dX_[i]);
        dY_[i] += dAlpha * (dy - dY_[i]);
        const float speed = std::hypot(dX_[i], dY_[i]);
        const float cutoff = minCutoff + beta * speed;
        const float alpha = 1.f / (1.f + 1.f / (kTwoPi * cutoff * safeDt));
        outX[i] += alpha * (tx - outX[i]);
        outY[i] += alpha * (ty - outY[i]);
      }
    }

    filterInit_ = true;
    return {healthyCount >= 3, maxErr};
  }

  float computePinchRatio() const {
    const float baseDx = (outX[2] - outX[3]) * static_cast<float>(w0);
    const float baseDy = (outY[2] - outY[3]) * static_cast<float>(h0);
    const float tipDx = (outX[0] - outX[1]) * static_cast<float>(w0);
    const float tipDy = (outY[0] - outY[1]) * static_cast<float>(h0);
    const float baseSpan = std::max(10.f, std::hypot(baseDx, baseDy));
    return std::hypot(tipDx, tipDy) / (baseSpan * 1.45f);
  }

private:
  std::vector<uint8_t> prev0_;
  std::vector<uint8_t> curr0_;
  std::vector<uint8_t> prev1_;
  std::vector<uint8_t> curr1_;
  std::array<float, kPointCount> dX_{};
  std::array<float, kPointCount> dY_{};
  bool hasPrev_ = false;
  bool filterInit_ = false;

  void buildCoarsePyramid() {
    for (int y = 0; y < h1; ++y) {
      const uint8_t* r0 = curr0_.data() + (y << 1) * w0;
      const uint8_t* r1 = r0 + w0;
      uint8_t* dst = curr1_.data() + y * w1;
      for (int x = 0; x < w1; ++x) {
        const int x0 = x << 1;
        dst[x] = static_cast<uint8_t>((r0[x0] + r0[x0 + 1] + r1[x0] + r1[x0 + 1]) >> 2);
      }
    }
  }

  static inline float sample(const uint8_t* buf, int w, int h, float x, float y) {
    const float cx = std::clamp(x, 0.f, static_cast<float>(w) - 1.001f);
    const float cy = std::clamp(y, 0.f, static_cast<float>(h) - 1.001f);
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const float fx = cx - static_cast<float>(x0);
    const float fy = cy - static_cast<float>(y0);
    const int i00 = y0 * w + x0;
    const float top = buf[i00] + (buf[i00 + 1] - buf[i00]) * fx;
    const float bot = buf[i00 + w] + (buf[i00 + w + 1] - buf[i00 + w]) * fx;
    return top + (bot - top) * fy;
  }

  static bool lkTrackLevel(
      const uint8_t* I,
      const uint8_t* J,
      int w,
      int h,
      float px,
      float py,
      float initDx,
      float initDy,
      int halfWin,
      int iters,
      Vec2& out) {
    const int win = halfWin * 2 + 1;
    if (px < halfWin + 1 || py < halfWin + 1 || px >= w - halfWin - 1 || py >= h - halfWin - 1) {
      out = {px + initDx, py + initDy};
      return false;
    }

    float gxx = 0.f;
    float gyy = 0.f;
    float gxy = 0.f;

    for (int dy = -halfWin; dy <= halfWin; ++dy) {
      for (int dx = -halfWin; dx <= halfWin; ++dx) {
        const float ix = (sample(I, w, h, px + dx + 1, py + dy) -
                          sample(I, w, h, px + dx - 1, py + dy)) *
                         0.5f;
        const float iy = (sample(I, w, h, px + dx, py + dy + 1) -
                          sample(I, w, h, px + dx, py + dy - 1)) *
                         0.5f;
        gxx += ix * ix;
        gyy += iy * iy;
        gxy += ix * iy;
      }
    }

    const float det = gxx * gyy - gxy * gxy;
    if (det < 80.f * static_cast<float>(win)) {
      out = {px + initDx, py + initDy};
      return false;
    }

    const float invDet = 1.f / det;
    float ux = initDx;
    float uy = initDy;

    for (int k = 0; k < iters; ++k) {
      float bx = 0.f;
      float by = 0.f;
      for (int dy = -halfWin; dy <= halfWin; ++dy) {
        for (int dx = -halfWin; dx <= halfWin; ++dx) {
          const float sx = px + dx;
          const float sy = py + dy;
          const float iVal = sample(I, w, h, sx, sy);
          const float jVal = sample(J, w, h, sx + ux, sy + uy);
          const float dt = iVal - jVal;
          const float ix = (sample(I, w, h, sx + 1, sy) - sample(I, w, h, sx - 1, sy)) * 0.5f;
          const float iy = (sample(I, w, h, sx, sy + 1) - sample(I, w, h, sx, sy - 1)) * 0.5f;
          bx += dt * ix;
          by += dt * iy;
        }
      }
      const float stepX = (gyy * bx - gxy * by) * invDet;
      const float stepY = (-gxy * bx + gxx * by) * invDet;
      ux += std::clamp(stepX, -4.f, 4.f);
      uy += std::clamp(stepY, -4.f, 4.f);
      if (stepX * stepX + stepY * stepY < 0.01f) break;
    }

    const float nx = px + ux;
    const float ny = py + uy;
    if (nx < 2.f || ny < 2.f || nx > w - 3.f || ny > h - 3.f || std::hypot(ux, uy) > 18.f) {
      out = {px, py};
      return false;
    }
    out = {nx, ny};
    return true;
  }
};

struct Config {
  bool bench = true;
  bool stdinGray = false;
  int stdinW = kWorkW;
  int stdinH = kWorkH;
  bool mirror = false;
  int benchFrames = 600;
  float pinchThreshold = 0.46f;
#ifdef USE_OPENCV
  bool opencvSource = false;
  bool headless = true;
  std::string source = "0";
#endif
};

void printHelp() {
  std::printf(
      "MicroHand Pinch C++17 (Zero-Dependency Thumb #4 + Index #8 Tracker)\n"
      "Usage:\n"
      "  ./microhand_pinch --bench [--frames 600]\n"
      "  ffmpeg -i http://127.0.0.1:8080/video -vf \"scale=240:180,hflip,format=gray\" -f rawvideo - | \\\n"
      "    ./microhand_pinch --stdin-gray 240 180\n"
#ifdef USE_OPENCV
      "  ./microhand_pinch --source http://127.0.0.1:8080/video [--gui]\n"
#endif
  );
}

Config parseArgs(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--bench") {
      cfg.bench = true;
      cfg.stdinGray = false;
    } else if (arg == "--frames" && i + 1 < argc) {
      cfg.benchFrames = std::max(60, std::atoi(argv[++i]));
    } else if (arg == "--stdin-gray" && i + 2 < argc) {
      cfg.bench = false;
      cfg.stdinGray = true;
      cfg.stdinW = std::clamp(std::atoi(argv[++i]), 64, 1920);
      cfg.stdinH = std::clamp(std::atoi(argv[++i]), 48, 1080);
    } else if (arg == "--mirror") {
      cfg.mirror = true;
#ifdef USE_OPENCV
    } else if (arg == "--source" && i + 1 < argc) {
      cfg.bench = false;
      cfg.opencvSource = true;
      cfg.source = argv[++i];
    } else if (arg == "--gui") {
      cfg.headless = false;
#endif
    } else if (arg == "--help" || arg == "-h") {
      printHelp();
      std::exit(0);
    }
  }
  return cfg;
}

void drawDisc(uint8_t* img, int w, int h, float cx, float cy, float radius, uint8_t color) {
  const int minX = std::max(0, static_cast<int>(cx - radius - 1.f));
  const int maxX = std::min(w - 1, static_cast<int>(cx + radius + 1.f));
  const int minY = std::max(0, static_cast<int>(cy - radius - 1.f));
  const int maxY = std::min(h - 1, static_cast<int>(cy + radius + 1.f));
  for (int y = minY; y <= maxY; ++y) {
    for (int x = minX; x <= maxX; ++x) {
      const float d = std::hypot(static_cast<float>(x) - cx, static_cast<float>(y) - cy);
      if (d <= radius) {
        img[y * w + x] = color;
      } else if (d < radius + 1.5f) {
        const float alpha = 1.f - (d - radius) / 1.5f;
        const float mixed = img[y * w + x] * (1.f - alpha) + color * alpha;
        img[y * w + x] = static_cast<uint8_t>(std::clamp(mixed, 0.f, 255.f));
      }
    }
  }
}

void renderSyntheticHand(uint8_t* buf, int w, int h, float tx, float ty, float ix, float iy) {
  std::memset(buf, 28, static_cast<size_t>(w * h));
  drawDisc(buf, w, h, tx - 10.f, ty + 24.f, 14.f, 160);
  drawDisc(buf, w, h, ix - 8.f, iy + 26.f, 14.f, 160);
  drawDisc(buf, w, h, tx, ty, 9.f, 220);
  drawDisc(buf, w, h, ix, iy, 9.f, 235);
}

int runBenchmark(int totalFrames, float pinchThreshold) {
  SparsePinchFlowTracker tracker(kWorkW, kWorkH);
  std::printf("=== MicroHand Pinch Pure C++17 Benchmark (%dx%d, %d frames) ===\n",
              kWorkW, kWorkH, totalFrames);
  std::printf("Tracker RAM    : %.1f KB (zero external deps, zero heap alloc per frame)\n",
              static_cast<double>(tracker.bufferBytes()) / 1024.0);

  float tx = 96.f + std::sin(0.f) * 20.f;
  float ty = 98.f + std::cos(0.f) * 14.f;
  float ix = 132.f + std::sin(1.4f) * 24.f;
  float iy = 82.f + std::cos(0.f) * 18.f;
  uint8_t* buf = tracker.beginNextFrame();
  renderSyntheticHand(buf, kWorkW, kWorkH, tx, ty, ix, iy);
  tracker.commitNextFrame();
  tracker.applyAnchor({
      Vec2{tx / kWorkW, ty / kWorkH},
      Vec2{ix / kWorkW, iy / kWorkH},
      Vec2{(tx - 10.f) / kWorkW, (ty + 24.f) / kWorkH},
      Vec2{(ix - 8.f) / kWorkW, (iy + 26.f) / kWorkH},
  });
  tracker.step(1.f / 60.f);

  const auto start = std::chrono::steady_clock::now();
  double sumThumbErr = 0.0;
  double sumIndexErr = 0.0;
  int pinchHits = 0;
  int healthyFrames = 0;

  for (int i = 0; i < totalFrames; ++i) {
    const float phase = static_cast<float>(i + 1) * 0.08f;
    tx = 96.f + std::sin(phase) * 20.f;
    ty = 98.f + std::cos(phase * 0.7f) * 14.f;
    ix = 132.f + std::sin(phase + 1.4f) * 24.f;
    iy = 82.f + std::cos(phase * 0.9f) * 18.f;

    uint8_t* nextBuf = tracker.beginNextFrame();
    renderSyntheticHand(nextBuf, kWorkW, kWorkH, tx, ty, ix, iy);
    tracker.commitNextFrame();

    const FlowResult res = tracker.step(1.f / 60.f);
    if (res.healthy) ++healthyFrames;
    if (tracker.computePinchRatio() < pinchThreshold) ++pinchHits;

    sumThumbErr += std::hypot(tracker.outX[0] * kWorkW - tx, tracker.outY[0] * kWorkH - ty);
    sumIndexErr += std::hypot(tracker.outX[1] * kWorkW - ix, tracker.outY[1] * kWorkH - iy);
  }

  const auto end = std::chrono::steady_clock::now();
  const double elapsedMs =
      std::chrono::duration<double, std::milli>(end - start).count();
  const double avgMs = elapsedMs / static_cast<double>(totalFrames);
  const double fps = 1000.0 / std::max(0.001, avgMs);

  std::printf("Avg frame time : %.3f ms (render + pyramid + PyrLK + FB + 1-Euro)\n", avgMs);
  std::printf("Estimated FPS  : %.1f FPS\n", fps);
  std::printf("Avg thumb err  : %.2f px\n", sumThumbErr / static_cast<double>(totalFrames));
  std::printf("Avg index err  : %.2f px\n", sumIndexErr / static_cast<double>(totalFrames));
  std::printf("Healthy frames : %d / %d\n", healthyFrames, totalFrames);
  std::printf("Pinch triggers : %d\n", pinchHits);
  return 0;
}

int runStdinGray(int inW, int inH, bool mirror, float pinchThreshold) {
  const size_t frameBytes = static_cast<size_t>(inW * inH);
  std::vector<uint8_t> raw(frameBytes);
  SparsePinchFlowTracker tracker(kWorkW, kWorkH);
  tracker.autoSeedDefault();

  std::printf("Reading raw 8-bit grayscale %dx%d frames from stdin... Press Ctrl+C to stop.\n",
              inW, inH);
  std::fflush(stdout);

  auto prevTs = std::chrono::steady_clock::now();
  auto printTs = prevTs;
  int frames = 0;

  while (std::fread(raw.data(), 1, frameBytes, stdin) == frameBytes) {
    const auto now = std::chrono::steady_clock::now();
    const float dt = std::chrono::duration<float>(now - prevTs).count();
    prevTs = now;

    const auto t0 = std::chrono::steady_clock::now();
    tracker.ingestGray(raw.data(), inW, inH, mirror);
    const FlowResult res = tracker.step(dt);
    const double procMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const float pinchRatio = tracker.computePinchRatio();
    const bool pinching = pinchRatio < pinchThreshold;

    ++frames;
    const double printElapsed = std::chrono::duration<double>(now - printTs).count();
    if (printElapsed >= 0.25) {
      const float fps = static_cast<float>(frames / printElapsed);
      frames = 0;
      printTs = now;
      std::printf(
          "\rFPS:%5.1f | %4.2f ms | thumb:(%3.0f,%3.0f) | index:(%3.0f,%3.0f) | pinch:%3.0f%% %s %s  ",
          fps, procMs,
          tracker.outX[0] * 100.f, tracker.outY[0] * 100.f,
          tracker.outX[1] * 100.f, tracker.outY[1] * 100.f,
          std::min(100.f, pinchRatio * 100.f),
          res.healthy ? "OK" : "!!",
          pinching ? "[PINCH]" : "       ");
      std::fflush(stdout);
    }
  }

  std::printf("\nStream ended.\n");
  return 0;
}

#ifdef USE_OPENCV
int runOpenCvSource(const Config& cfg) {
  cv::VideoCapture cap;
  const bool isNumeric = !cfg.source.empty() &&
                         std::all_of(cfg.source.begin(), cfg.source.end(), ::isdigit);
  if (isNumeric) cap.open(std::stoi(cfg.source));
  else cap.open(cfg.source);

  if (!cap.isOpened()) {
    std::fprintf(stderr, "[!] Could not open OpenCV source '%s'.\n", cfg.source.c_str());
    return 1;
  }

  SparsePinchFlowTracker tracker(kWorkW, kWorkH);
  tracker.autoSeedDefault();
  cv::Mat raw, small, gray;
  auto prevTs = std::chrono::steady_clock::now();
  auto printTs = prevTs;
  int frames = 0;

  while (cap.read(raw) && !raw.empty()) {
    const auto now = std::chrono::steady_clock::now();
    const float dt = std::chrono::duration<float>(now - prevTs).count();
    prevTs = now;

    cv::flip(raw, raw, 1);
    cv::resize(raw, small, cv::Size(kWorkW, kWorkH), 0, 0, cv::INTER_AREA);
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);

    const auto t0 = std::chrono::steady_clock::now();
    tracker.ingestGray(gray.data, gray.cols, gray.rows, false);
    tracker.step(dt);
    const double procMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const float pinchRatio = tracker.computePinchRatio();
    const bool pinching = pinchRatio < cfg.pinchThreshold;
    ++frames;

    const double printElapsed = std::chrono::duration<double>(now - printTs).count();
    if (printElapsed >= 0.25) {
      const float fps = static_cast<float>(frames / printElapsed);
      frames = 0;
      printTs = now;
      std::printf("\rFPS:%5.1f | %4.2f ms | pinch:%3.0f%% %s  ",
                  fps, procMs, std::min(100.f, pinchRatio * 100.f),
                  pinching ? "[PINCH]" : "       ");
      std::fflush(stdout);
    }

    if (!cfg.headless) {
      const cv::Point tPt(static_cast<int>(tracker.outX[0] * raw.cols),
                          static_cast<int>(tracker.outY[0] * raw.rows));
      const cv::Point iPt(static_cast<int>(tracker.outX[1] * raw.cols),
                          static_cast<int>(tracker.outY[1] * raw.rows));
      cv::line(raw, tPt, iPt, pinching ? cv::Scalar(120, 220, 80) : cv::Scalar(160, 160, 160), 2);
      cv::circle(raw, tPt, 8, cv::Scalar(0, 180, 255), 2);
      cv::circle(raw, iPt, 8, cv::Scalar(255, 220, 0), 2);
      cv::imshow("MicroHand Pinch C++", raw);
      if (cv::waitKey(1) == 'q') break;
    }
  }
  std::printf("\nStopped.\n");
  return 0;
}
#endif

} // namespace

int main(int argc, char** argv) {
  const Config cfg = parseArgs(argc, argv);

  if (cfg.stdinGray) {
    return runStdinGray(cfg.stdinW, cfg.stdinH, cfg.mirror, cfg.pinchThreshold);
  }
#ifdef USE_OPENCV
  if (cfg.opencvSource) {
    return runOpenCvSource(cfg);
  }
#endif
  return runBenchmark(cfg.benchFrames, cfg.pinchThreshold);
}
