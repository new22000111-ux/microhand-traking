// MicroHand Pinch — Zero-Dependency Pure C++17 Thumb & Index Tracker (Termux / Linux)
//
// Targets 60+ FPS on 2 GB RAM ARM64 devices with ~105.6 KB tracking RAM.
// Default build requires NO OpenCV, NO X11, and NO CMake — compiles in ~1s with clang++.
//
// Features:
//   - Full RGB24 color live viewer (--stdin-rgb W H --web 8090)
//   - Stale-frame pipe draining (ioctl FIONREAD) to eliminate multi-second ffmpeg/stdin lag
//   - Mirror & 0/90/180/270 rotation buttons directly inside the browser viewer
//   - Pre-allocated 2-level grayscale pyramid (240x180 fine + 120x90 coarse) for optical flow
//   - Forward-Backward consistency check + 1-Euro Filter smoothing
//   - Tap-to-anchor, motion-based re-seed, live pinch % & pinch-to-draw canvas
//   - Optional ANSI terminal preview (--ascii) and camera-free demo (--demo-web 8090)
//
// Usage:
//   ./microhand_pinch --bench [--frames 600]
//   ./microhand_pinch --demo-web 8090
//   ffmpeg -loglevel error -fflags nobuffer -flags low_delay -probesize 32768 -analyzeduration 0 -i http://127.0.0.1:8080/video
//     -vf "scale=240:180,format=rgb24" -f rawvideo - | ./microhand_pinch --stdin-rgb 240 180 --web 8090

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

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
constexpr uint32_t kFrameMagic = 0x4D485032u; // "MHP2" (supports gray or RGB24 via flag bit 3)
constexpr size_t kFrameHeaderBytes = 60;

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
        curr1_(static_cast<size_t>((fineW >> 1) * (fineH >> 1)), 0),
        rgb0_(static_cast<size_t>(fineW * fineH * 3), 0) {}

  size_t bufferBytes() const {
    return prev0_.size() + curr0_.size() + prev1_.size() + curr1_.size() +
           sizeof(rawX) + sizeof(rawY) + sizeof(outX) + sizeof(outY) +
           sizeof(dX_) + sizeof(dY_) + sizeof(pointError);
  }

  const uint8_t* currentGray() const { return curr0_.data(); }
  const uint8_t* currentRgb() const { return rgb0_.data(); }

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
      const float tx = std::clamp(ptsNorm[i].x, 0.02f, 0.98f);
      const float ty = std::clamp(ptsNorm[i].y, 0.02f, 0.98f);
      rawX[i] = rawX[i] + (tx - rawX[i]) * useBlend;
      rawY[i] = rawY[i] + (ty - rawY[i]) * useBlend;
      if (!initialized || blend >= 0.99f) {
        outX[i] = tx;
        outY[i] = ty;
        dX_[i] = 0.f;
        dY_[i] = 0.f;
      }
      pointError[i] = 0.f;
    }
    initialized = true;
    if (blend >= 0.99f) filterInit_ = false;
  }

  void anchorFromTips(float tx, float ty, float ix, float iy) {
    const float cx = (tx + ix) * 0.5f;
    const float cy = (ty + iy) * 0.5f;
    const float span = std::clamp(std::hypot(tx - ix, ty - iy), 0.08f, 0.35f);
    const float baseOffsetY = std::max(0.11f, span * 0.85f);
    applyAnchor({
        Vec2{tx, ty},
        Vec2{ix, iy},
        Vec2{std::clamp(tx * 0.65f + cx * 0.35f, 0.04f, 0.96f), std::clamp(cy + baseOffsetY, 0.06f, 0.96f)},
        Vec2{std::clamp(ix * 0.65f + cx * 0.35f, 0.04f, 0.96f), std::clamp(cy + baseOffsetY * 0.85f, 0.06f, 0.96f)},
    }, 1.0f);
  }

  void autoSeedDefault() {
    anchorFromTips(0.42f, 0.52f, 0.58f, 0.40f);
  }

  bool seedFromMotion() {
    if (!hasPrev_) return false;
    double sumW = 0.0;
    double sumX = 0.0;
    double sumY = 0.0;
    for (int y = 8; y < h0 - 8; y += 2) {
      const int row = y * w0;
      for (int x = 8; x < w0 - 8; x += 2) {
        const int diff = std::abs(static_cast<int>(curr0_[row + x]) - static_cast<int>(prev0_[row + x]));
        if (diff > 22) {
          const double w = static_cast<double>(diff);
          sumW += w;
          sumX += static_cast<double>(x) * w;
          sumY += static_cast<double>(y) * w;
        }
      }
    }
    if (sumW < 2500.0) return false;
    const float cx = std::clamp(static_cast<float>(sumX / sumW) / static_cast<float>(w0), 0.16f, 0.84f);
    const float cy = std::clamp(static_cast<float>(sumY / sumW) / static_cast<float>(h0), 0.16f, 0.82f);
    anchorFromTips(cx - 0.08f, cy + 0.04f, cx + 0.08f, cy - 0.07f);
    return true;
  }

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

  void ingestRgb(const uint8_t* rgb, int srcW, int srcH, bool mirror = false) {
    prev0_.swap(curr0_);
    prev1_.swap(curr1_);

    if (srcW == w0 && srcH == h0 && !mirror) {
      std::memcpy(rgb0_.data(), rgb, static_cast<size_t>(w0 * h0 * 3));
      const size_t n = static_cast<size_t>(w0 * h0);
      for (size_t i = 0, j = 0; i < n; ++i, j += 3) {
        curr0_[i] = static_cast<uint8_t>((77 * rgb[j] + 150 * rgb[j + 1] + 29 * rgb[j + 2]) >> 8);
      }
    } else {
      for (int y = 0; y < h0; ++y) {
        const int sy = (y * srcH) / h0;
        const uint8_t* srcRow = rgb + sy * srcW * 3;
        uint8_t* dstGray = curr0_.data() + y * w0;
        uint8_t* dstRgb = rgb0_.data() + y * w0 * 3;
        for (int x = 0; x < w0; ++x) {
          const int mx = mirror ? (w0 - 1 - x) : x;
          const int sx = (mx * srcW) / w0;
          const uint8_t r = srcRow[sx * 3 + 0];
          const uint8_t g = srcRow[sx * 3 + 1];
          const uint8_t b = srcRow[sx * 3 + 2];
          dstRgb[x * 3 + 0] = r;
          dstRgb[x * 3 + 1] = g;
          dstRgb[x * 3 + 2] = b;
          dstGray[x] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
        }
      }
    }

    buildCoarsePyramid();
    hasPrev_ = true;
  }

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

      Vec2 c1{};
      const bool ok1 = lkTrackLevel(
          prev1_.data(), curr1_.data(), w1, h1,
          px0 * 0.5f, py0 * 0.5f, 0.f, 0.f, 4, 4, c1);
      const float initDx = ok1 ? (c1.x * 2.f - px0) : 0.f;
      const float initDy = ok1 ? (c1.y * 2.f - py0) : 0.f;

      Vec2 nextPt{};
      const bool okFwd = lkTrackLevel(
          prev0_.data(), curr0_.data(), w0, h0,
          px0, py0, initDx, initDy, 5, 4, nextPt);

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
        rawX[i] = std::clamp(nextPt.x / static_cast<float>(w0), 0.02f, 0.98f);
        rawY[i] = std::clamp(nextPt.y / static_cast<float>(h0), 0.02f, 0.98f);
        ++healthyCount;
      }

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
  std::vector<uint8_t> rgb0_;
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

struct SharedState {
  std::mutex mu;
  std::vector<uint8_t> packet = std::vector<uint8_t>(kFrameHeaderBytes + kWorkW * kWorkH * 3, 0);
  size_t packetSize = kFrameHeaderBytes + kWorkW * kWorkH;
  std::atomic<bool> running{true};

  std::atomic<int> pendingCmd{0}; // 0=none, 1=center, 2=motion-seed, 3=custom anchor
  std::atomic<float> anchorTx{0.42f};
  std::atomic<float> anchorTy{0.52f};
  std::atomic<float> anchorIx{0.58f};
  std::atomic<float> anchorIy{0.40f};
};

void publishFrame(
    SharedState& state,
    const SparsePinchFlowTracker& tracker,
    float pinchRatio,
    float fps,
    float procMs,
    const FlowResult& res,
    bool pinching,
    bool isRgb) {
  std::lock_guard<std::mutex> lock(state.mu);
  const size_t payloadBytes = static_cast<size_t>(tracker.w0 * tracker.h0) * (isRgb ? 3u : 1u);
  state.packetSize = kFrameHeaderBytes + payloadBytes;
  uint8_t* p = state.packet.data();
  const uint32_t magic = kFrameMagic;
  const uint16_t w = static_cast<uint16_t>(tracker.w0);
  const uint16_t h = static_cast<uint16_t>(tracker.h0);
  const float pts[8] = {
      tracker.outX[0], tracker.outY[0],
      tracker.outX[1], tracker.outY[1],
      tracker.outX[2], tracker.outY[2],
      tracker.outX[3], tracker.outY[3],
  };
  uint32_t flags = 0;
  if (res.healthy) flags |= 1u;
  if (pinching) flags |= 2u;
  if (tracker.initialized) flags |= 4u;
  if (isRgb) flags |= 8u;

  std::memcpy(p + 0, &magic, 4);
  std::memcpy(p + 4, &w, 2);
  std::memcpy(p + 6, &h, 2);
  std::memcpy(p + 8, pts, 32);
  std::memcpy(p + 40, &pinchRatio, 4);
  std::memcpy(p + 44, &fps, 4);
  std::memcpy(p + 48, &procMs, 4);
  std::memcpy(p + 52, &res.maxFbError, 4);
  std::memcpy(p + 56, &flags, 4);
  std::memcpy(p + kFrameHeaderBytes, isRgb ? tracker.currentRgb() : tracker.currentGray(), payloadBytes);
}

void applyPendingCommand(SharedState& state, SparsePinchFlowTracker& tracker) {
  const int cmd = state.pendingCmd.exchange(0);
  if (cmd == 1) {
    tracker.autoSeedDefault();
  } else if (cmd == 2) {
    if (!tracker.seedFromMotion()) {
      tracker.autoSeedDefault();
    }
  } else if (cmd == 3) {
    tracker.anchorFromTips(
        state.anchorTx.load(),
        state.anchorTy.load(),
        state.anchorIx.load(),
        state.anchorIy.load());
  }
}

// Drain stale queued frames from stdin pipe so video never lags seconds behind
bool readLatestFrame(uint8_t* dst, size_t frameBytes) {
  if (std::fread(dst, 1, frameBytes, stdin) != frameBytes) {
    return false;
  }
  int avail = 0;
  if (::ioctl(STDIN_FILENO, FIONREAD, &avail) == 0 && avail >= static_cast<int>(frameBytes)) {
    const int skipFrames = std::min(8, avail / static_cast<int>(frameBytes));
    for (int i = 0; i < skipFrames; ++i) {
      if (std::fread(dst, 1, frameBytes, stdin) != frameBytes) {
        return false;
      }
    }
  }
  return true;
}

const char kViewerHtml[] = R"HTML(<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>MicroHand Pinch C++17 — معاينة ملونة</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#080B10;color:#E2E8F0;font-family:system-ui,-apple-system,sans-serif;min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:12px;gap:10px}
  header{width:100%;max-width:560px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1E293B;padding-bottom:8px}
  h1{font-size:15px;font-weight:700;color:#F8FAFC}
  .sub{font-size:11px;color:#94A3B8;font-family:monospace}
  .stage{position:relative;width:100%;max-width:560px;aspect-ratio:4/3;background:#0C1118;border:1px solid #1E293B;overflow:hidden;touch-action:none}
  canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
  .metrics{width:100%;max-width:560px;display:grid;grid-template-columns:repeat(4,1fr);border:1px solid #1E293B;background:#0C1118}
  .m{padding:8px 6px;text-align:center;border-left:1px solid #1E293B}
  .m:last-child{border-left:0}
  .k{font-size:10px;color:#94A3B8}
  .v{font-size:14px;font-weight:700;font-family:monospace;direction:ltr;margin-top:2px;color:#E2E8F0}
  .v.cyan{color:#22D3EE}.v.amber{color:#FBBF24}.v.green{color:#4ADE80}
  .bar{width:100%;max-width:560px;display:flex;flex-wrap:wrap;gap:6px}
  button{flex:1;min-width:96px;padding:9px 8px;font-size:12px;font-weight:600;border:1px solid #334155;background:#0F172A;color:#E2E8F0;cursor:pointer}
  button.primary{background:#06B6D4;border-color:#06B6D4;color:#020617}
  button.active{border-color:#F59E0B;color:#FCD34D;background:#1E1B0E}
  .hint{width:100%;max-width:560px;font-size:11px;color:#94A3B8;line-height:1.6;text-align:center}
</style>
</head>
<body>
<header>
  <h1>MicroHand C++17 (ملوّن · بدون تأخير)</h1>
  <span class="sub" id="status">جارٍ الاتصال...</span>
</header>
<div class="stage" id="stage">
  <canvas id="vid" width="240" height="180"></canvas>
  <canvas id="ink" width="480" height="360"></canvas>
  <canvas id="ovl" width="480" height="360"></canvas>
</div>
<div class="metrics">
  <div class="m"><div class="k">FPS</div><div class="v cyan" id="fps">0</div></div>
  <div class="m"><div class="k">زمن المعالجة</div><div class="v" id="ms">0.0ms</div></div>
  <div class="m"><div class="k">القرصة</div><div class="v" id="pinch">0%</div></div>
  <div class="m"><div class="k">الحالة</div><div class="v green" id="ok">--</div></div>
</div>
<div class="bar">
  <button id="btnPick" class="primary">تثبيت النقطتين</button>
  <button id="btnRot">تدوير 0°</button>
  <button id="btnMirror" class="active">مرآة</button>
  <button id="btnMotion">تحديد بالحركة</button>
  <button id="btnDraw">رسم</button>
  <button id="btnClear">مسح</button>
</div>
<div class="hint" id="hint">استخدم زري «تدوير» و«مرآة» لتعديل اتجاه الكاميرا فورًا. لتتبع يدوي دقيق المس زر «تثبيت النقطتين» ثم طرف الإبهام ثم طرف السبابة.</div>
<script>
const srcC = document.createElement('canvas'); srcC.width = 240; srcC.height = 180;
const sctx = srcC.getContext('2d');
const img = sctx.createImageData(240, 180);

const vid = document.getElementById('vid'), vctx = vid.getContext('2d');
const ink = document.getElementById('ink'), ictx = ink.getContext('2d');
const ovl = document.getElementById('ovl'), octx = ovl.getContext('2d');
const fpsEl = document.getElementById('fps'), msEl = document.getElementById('ms');
const pinchEl = document.getElementById('pinch'), okEl = document.getElementById('ok');
const statusEl = document.getElementById('status'), hintEl = document.getElementById('hint');
const btnPick = document.getElementById('btnPick'), btnDraw = document.getElementById('btnDraw');
const btnRot = document.getElementById('btnRot'), btnMirror = document.getElementById('btnMirror');

let picking = 0, pickThumb = null, drawMode = false, lastInk = null;
let rotDeg = 0, mirror = true;

function rawToDisp(rx, ry){
  let x = rx - 0.5, y = ry - 0.5;
  const rad = rotDeg * Math.PI / 180, c = Math.cos(rad), s = Math.sin(rad);
  let dx = x * c - y * s, dy = x * s + y * c;
  if (mirror) dx = -dx;
  return [dx + 0.5, dy + 0.5];
}
function dispToRaw(dx0, dy0){
  let x = dx0 - 0.5, y = dy0 - 0.5;
  if (mirror) x = -x;
  const rad = -rotDeg * Math.PI / 180, c = Math.cos(rad), s = Math.sin(rad);
  return [
    Math.max(0.02, Math.min(0.98, x * c - y * s + 0.5)),
    Math.max(0.02, Math.min(0.98, x * s + y * c + 0.5))
  ];
}

btnRot.onclick = () => { rotDeg = (rotDeg + 90) % 360; btnRot.textContent = 'تدوير ' + rotDeg + '°'; };
btnMirror.onclick = () => { mirror = !mirror; btnMirror.classList.toggle('active', mirror); };
btnPick.onclick = () => {
  picking = 1; pickThumb = null; btnPick.classList.add('active');
  hintEl.textContent = 'الخطوة 1/2: المس طرف الإبهام (#4) على الصورة.';
};
document.getElementById('btnMotion').onclick = () => fetch('/motion-seed',{method:'POST'});
btnDraw.onclick = () => { drawMode = !drawMode; lastInk = null; btnDraw.classList.toggle('active', drawMode); };
document.getElementById('btnClear').onclick = () => ictx.clearRect(0,0,ink.width,ink.height);

ovl.addEventListener('pointerdown', (e) => {
  if (!picking) return;
  const r = ovl.getBoundingClientRect();
  const dx = Math.max(0.02, Math.min(0.98, (e.clientX - r.left) / r.width));
  const dy = Math.max(0.02, Math.min(0.98, (e.clientY - r.top) / r.height));
  const [rx, ry] = dispToRaw(dx, dy);
  if (picking === 1) {
    pickThumb = [rx, ry]; picking = 2;
    hintEl.textContent = 'الخطوة 2/2: المس طرف السبابة (#8) على الصورة.';
  } else {
    picking = 0; btnPick.classList.remove('active');
    fetch(`/anchor?tx=${pickThumb[0].toFixed(3)}&ty=${pickThumb[1].toFixed(3)}&ix=${rx.toFixed(3)}&iy=${ry.toFixed(3)}`, {method:'POST'});
    hintEl.textContent = 'تم تثبيت النقطتين بنجاح.';
    pickThumb = null;
  }
});

async function loop() {
  try {
    const res = await fetch('/frame.bin', {cache:'no-store'});
    if (res.ok) {
      const buf = await res.arrayBuffer();
      if (buf.byteLength >= 60) {
        const dv = new DataView(buf);
        if (dv.getUint32(0, true) === 0x4D485032) {
          const w = dv.getUint16(4, true), h = dv.getUint16(6, true);
          const flags = dv.getUint32(56, true);
          const healthy = (flags & 1) !== 0;
          const pinching = (flags & 2) !== 0;
          const isRgb = (flags & 8) !== 0;
          const expected = 60 + w * h * (isRgb ? 3 : 1);
          if (buf.byteLength === expected) {
            const px = new Uint8Array(buf, 60, w * h * (isRgb ? 3 : 1));
            const d = img.data;
            if (isRgb) {
              for (let i = 0, j = 0; i < px.length; i += 3, j += 4) {
                d[j]=px[i]; d[j+1]=px[i+1]; d[j+2]=px[i+2]; d[j+3]=255;
              }
            } else {
              for (let i = 0, j = 0; i < px.length; i++, j += 4) {
                const g = px[i]; d[j]=g; d[j+1]=g; d[j+2]=g; d[j+3]=255;
              }
            }
            sctx.putImageData(img, 0, 0);

            vctx.save();
            vctx.setTransform(1,0,0,1,0,0);
            vctx.clearRect(0,0,vid.width,vid.height);
            vctx.translate(vid.width/2, vid.height/2);
            if (mirror) vctx.scale(-1, 1);
            const rotated = rotDeg === 90 || rotDeg === 270;
            vctx.scale(vid.width / (rotated ? h : w), vid.height / (rotated ? w : h));
            vctx.rotate(rotDeg * Math.PI / 180);
            vctx.drawImage(srcC, -w/2, -h/2, w, h);
            vctx.restore();

            const [tx, ty] = rawToDisp(dv.getFloat32(8, true), dv.getFloat32(12, true));
            const [ix, iy] = rawToDisp(dv.getFloat32(16, true), dv.getFloat32(20, true));
            const [tbX, tbY] = rawToDisp(dv.getFloat32(24, true), dv.getFloat32(28, true));
            const [ibX, ibY] = rawToDisp(dv.getFloat32(32, true), dv.getFloat32(36, true));
            const ratio = dv.getFloat32(40, true);
            const fps = dv.getFloat32(44, true);
            const ms = dv.getFloat32(48, true);

            const W = ovl.width, H = ovl.height;
            octx.clearRect(0, 0, W, H);
            const tpx = tx*W, tpy = ty*H, ipx = ix*W, ipy = iy*H;

            octx.strokeStyle = 'rgba(148,163,184,0.4)'; octx.lineWidth = 1.5;
            octx.beginPath();
            octx.moveTo(tbX*W, tbY*H); octx.lineTo(tpx, tpy);
            octx.moveTo(ibX*W, ibY*H); octx.lineTo(ipx, ipy);
            octx.stroke();

            octx.strokeStyle = pinching ? '#4ADE80' : '#94A3B8';
            octx.lineWidth = pinching ? 3.5 : 2;
            octx.beginPath(); octx.moveTo(tpx, tpy); octx.lineTo(ipx, ipy); octx.stroke();

            octx.strokeStyle = '#FBBF24'; octx.lineWidth = 2.5;
            octx.beginPath(); octx.arc(tpx, tpy, 10, 0, Math.PI*2); octx.stroke();
            octx.fillStyle = '#FBBF24'; octx.font = 'bold 11px monospace';
            octx.fillText('#4', tpx+13, tpy+4);

            octx.strokeStyle = '#22D3EE'; octx.lineWidth = 2.5;
            octx.beginPath(); octx.arc(ipx, ipy, 10, 0, Math.PI*2); octx.stroke();
            octx.fillStyle = '#22D3EE';
            octx.fillText('#8', ipx+13, ipy+4);

            if (drawMode && pinching) {
              const mx = (tpx + ipx) * 0.5, my = (tpy + ipy) * 0.5;
              if (lastInk) {
                ictx.strokeStyle = '#22D3EE'; ictx.lineWidth = 4; ictx.lineCap = 'round';
                ictx.beginPath(); ictx.moveTo(lastInk[0], lastInk[1]); ictx.lineTo(mx, my); ictx.stroke();
              }
              lastInk = [mx, my];
            } else { lastInk = null; }

            fpsEl.textContent = fps.toFixed(1);
            msEl.textContent = ms.toFixed(2) + 'ms';
            pinchEl.textContent = Math.min(100, Math.round(ratio*100)) + '%';
            pinchEl.className = 'v ' + (pinching ? 'green' : '');
            okEl.textContent = pinching ? 'PINCH' : (healthy ? 'OK' : 'LOW');
            okEl.className = 'v ' + (pinching ? 'green' : (healthy ? 'cyan' : 'amber'));
            statusEl.textContent = (isRgb ? 'RGB ' : 'GRAY ') + w + 'x' + h;
          }
        }
      }
    }
  } catch (_) {
    statusEl.textContent = 'إعادة اتصال...';
  }
  setTimeout(() => requestAnimationFrame(loop), 0);
}
loop();
</script>
</body>
</html>
)HTML";

bool sendAll(int fd, const void* data, size_t len) {
  const uint8_t* ptr = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, ptr + sent, len - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

void sendHttpResponse(int fd, const char* status, const char* contentType, const void* body, size_t bodyLen) {
  char header[256];
  const int hlen = std::snprintf(
      header, sizeof(header),
      "HTTP/1.1 %s\r\n"
      "Content-Type: %s\r\n"
      "Content-Length: %zu\r\n"
      "Cache-Control: no-store\r\n"
      "Connection: close\r\n\r\n",
      status, contentType, bodyLen);
  if (hlen > 0 && sendAll(fd, header, static_cast<size_t>(hlen)) && bodyLen > 0) {
    sendAll(fd, body, bodyLen);
  }
}

float queryFloat(const std::string& path, const char* key, float fallback) {
  const std::string token = std::string(key) + "=";
  const size_t pos = path.find(token);
  if (pos == std::string::npos) return fallback;
  const char* start = path.c_str() + pos + token.size();
  char* endPtr = nullptr;
  const float val = std::strtof(start, &endPtr);
  if (endPtr == start || !std::isfinite(val)) return fallback;
  return std::clamp(val, 0.02f, 0.98f);
}

void runHttpServer(SharedState& state, int port) {
  const int serverFd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (serverFd < 0) {
    std::fprintf(stderr, "[!] Failed to create HTTP socket.\n");
    return;
  }

  int opt = 1;
  ::setsockopt(serverFd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));

  if (::bind(serverFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
      ::listen(serverFd, 8) < 0) {
    std::fprintf(stderr, "[!] Could not bind HTTP preview on 127.0.0.1:%d\n", port);
    ::close(serverFd);
    return;
  }

  std::vector<uint8_t> scratch;
  scratch.reserve(kFrameHeaderBytes + kWorkW * kWorkH * 3);

  while (state.running.load()) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(serverFd, &rfds);
    timeval tv{0, 200000};
    const int ready = ::select(serverFd + 1, &rfds, nullptr, nullptr, &tv);
    if (ready <= 0) continue;

    const int clientFd = ::accept(serverFd, nullptr, nullptr);
    if (clientFd < 0) continue;

    char reqBuf[1024];
    const ssize_t n = ::recv(clientFd, reqBuf, sizeof(reqBuf) - 1, 0);
    if (n > 0) {
      reqBuf[n] = '\0';
      const char* sp1 = std::strchr(reqBuf, ' ');
      const char* sp2 = sp1 ? std::strchr(sp1 + 1, ' ') : nullptr;
      std::string path = (sp1 && sp2) ? std::string(sp1 + 1, static_cast<size_t>(sp2 - (sp1 + 1))) : "/";

      if (path == "/" || path.rfind("/index.html", 0) == 0) {
        sendHttpResponse(clientFd, "200 OK", "text/html; charset=utf-8", kViewerHtml, sizeof(kViewerHtml) - 1);
      } else if (path.rfind("/frame.bin", 0) == 0) {
        size_t sz = 0;
        {
          std::lock_guard<std::mutex> lock(state.mu);
          sz = state.packetSize;
          scratch.assign(state.packet.begin(), state.packet.begin() + static_cast<std::ptrdiff_t>(sz));
        }
        sendHttpResponse(clientFd, "200 OK", "application/octet-stream", scratch.data(), sz);
      } else if (path.rfind("/center", 0) == 0) {
        state.pendingCmd.store(1);
        sendHttpResponse(clientFd, "200 OK", "text/plain", "ok", 2);
      } else if (path.rfind("/motion-seed", 0) == 0) {
        state.pendingCmd.store(2);
        sendHttpResponse(clientFd, "200 OK", "text/plain", "ok", 2);
      } else if (path.rfind("/anchor", 0) == 0) {
        state.anchorTx.store(queryFloat(path, "tx", 0.42f));
        state.anchorTy.store(queryFloat(path, "ty", 0.52f));
        state.anchorIx.store(queryFloat(path, "ix", 0.58f));
        state.anchorIy.store(queryFloat(path, "iy", 0.40f));
        state.pendingCmd.store(3);
        sendHttpResponse(clientFd, "200 OK", "text/plain", "ok", 2);
      } else {
        sendHttpResponse(clientFd, "404 Not Found", "text/plain", "not found", 9);
      }
    }
    ::close(clientFd);
  }
  ::close(serverFd);
}

void renderAsciiPreview(
    const SparsePinchFlowTracker& tracker,
    float fps,
    double procMs,
    float pinchRatio,
    bool healthy,
    bool pinching) {
  static constexpr int kCols = 48;
  static constexpr int kRows = 16;
  static constexpr char kRamp[] = " .:-=+*#%@";
  const uint8_t* gray = tracker.currentGray();

  const int tCol = std::clamp(static_cast<int>(tracker.outX[0] * kCols), 0, kCols - 1);
  const int tRow = std::clamp(static_cast<int>(tracker.outY[0] * kRows), 0, kRows - 1);
  const int iCol = std::clamp(static_cast<int>(tracker.outX[1] * kCols), 0, kCols - 1);
  const int iRow = std::clamp(static_cast<int>(tracker.outY[1] * kRows), 0, kRows - 1);

  std::string out;
  out.reserve(kCols * kRows * 4 + 256);
  out += "\x1b[H\x1b[2J";
  char header[160];
  std::snprintf(
      header, sizeof(header),
      "MicroHand C++17 | FPS:%5.1f | %4.2f ms | Pinch:%3.0f%% | %s %s\n",
      fps, procMs, std::min(100.f, pinchRatio * 100.f),
      healthy ? "OK" : "LOW", pinching ? "[PINCH]" : "       ");
  out += header;

  for (int r = 0; r < kRows; ++r) {
    const int sy = (r * tracker.h0) / kRows;
    for (int c = 0; c < kCols; ++c) {
      if (r == tRow && c == tCol && r == iRow && c == iCol) {
        out += "\x1b[1;32m*\x1b[0m";
      } else if (r == tRow && c == tCol) {
        out += "\x1b[1;33mT\x1b[0m";
      } else if (r == iRow && c == iCol) {
        out += "\x1b[1;36mI\x1b[0m";
      } else {
        const int sx = (c * tracker.w0) / kCols;
        const int g = gray[sy * tracker.w0 + sx];
        out.push_back(kRamp[(g * 9) / 255]);
      }
    }
    out.push_back('\n');
  }
  out += "\x1b[33mT\x1b[0m=Thumb(#4)  \x1b[36mI\x1b[0m=Index(#8)  Ctrl+C to exit\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
  std::fflush(stdout);
}

struct Config {
  bool bench = true;
  bool demoWeb = false;
  bool stdinGray = false;
  bool stdinRgb = false;
  bool webEnabled = false;
  bool ascii = false;
  bool mirror = false;
  int webPort = 8090;
  int stdinW = kWorkW;
  int stdinH = kWorkH;
  int benchFrames = 600;
  float pinchThreshold = 0.46f;
};

void printHelp() {
  std::printf(
      "MicroHand Pinch C++17 (Zero-Dependency Thumb #4 + Index #8 Tracker)\n"
      "Usage:\n"
      "  ./microhand_pinch --bench [--frames 600]\n"
      "  ./microhand_pinch --demo-web [8090]\n"
      "  ffmpeg -loglevel error -fflags nobuffer -flags low_delay -probesize 32768 -analyzeduration 0 \\\n"
      "    -i http://127.0.0.1:8080/video -vf \"scale=240:180,format=rgb24\" -f rawvideo - | \\\n"
      "    ./microhand_pinch --stdin-rgb 240 180 --web 8090\n");
}

Config parseArgs(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--bench") {
      cfg.bench = true;
      cfg.stdinGray = false;
      cfg.stdinRgb = false;
      cfg.demoWeb = false;
    } else if (arg == "--demo-web") {
      cfg.bench = false;
      cfg.demoWeb = true;
      cfg.webEnabled = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        cfg.webPort = std::clamp(std::atoi(argv[++i]), 1024, 65535);
      }
    } else if (arg == "--web") {
      cfg.webEnabled = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        cfg.webPort = std::clamp(std::atoi(argv[++i]), 1024, 65535);
      }
    } else if (arg == "--ascii") {
      cfg.ascii = true;
    } else if (arg == "--frames" && i + 1 < argc) {
      cfg.benchFrames = std::max(60, std::atoi(argv[++i]));
    } else if (arg == "--stdin-gray" && i + 2 < argc) {
      cfg.bench = false;
      cfg.demoWeb = false;
      cfg.stdinGray = true;
      cfg.stdinRgb = false;
      cfg.stdinW = std::clamp(std::atoi(argv[++i]), 64, 1920);
      cfg.stdinH = std::clamp(std::atoi(argv[++i]), 48, 1080);
    } else if (arg == "--stdin-rgb" && i + 2 < argc) {
      cfg.bench = false;
      cfg.demoWeb = false;
      cfg.stdinRgb = true;
      cfg.stdinGray = false;
      cfg.stdinW = std::clamp(std::atoi(argv[++i]), 64, 1920);
      cfg.stdinH = std::clamp(std::atoi(argv[++i]), 48, 1080);
    } else if (arg == "--mirror") {
      cfg.mirror = true;
    } else if (arg == "--help" || arg == "-h") {
      printHelp();
      std::exit(0);
    }
  }
  return cfg;
}

void drawDisc(uint8_t* img, int w, int h, float cx, float cy, float radius, uint8_t color, bool textured = false) {
  const int minX = std::max(0, static_cast<int>(cx - radius - 1.f));
  const int maxX = std::min(w - 1, static_cast<int>(cx + radius + 1.f));
  const int minY = std::max(0, static_cast<int>(cy - radius - 1.f));
  const int maxY = std::min(h - 1, static_cast<int>(cy + radius + 1.f));
  for (int y = minY; y <= maxY; ++y) {
    for (int x = minX; x <= maxX; ++x) {
      const float dx = static_cast<float>(x) - cx;
      const float dy = static_cast<float>(y) - cy;
      const float d = std::hypot(dx, dy);
      if (d <= radius + 1.5f) {
        float c = static_cast<float>(color);
        if (textured) {
          c += (std::sin(dx * 0.9f) * std::cos(dy * 0.9f)) * 18.f;
        }
        if (d <= radius) {
          img[y * w + x] = static_cast<uint8_t>(std::clamp(c, 0.f, 255.f));
        } else {
          const float alpha = 1.f - (d - radius) / 1.5f;
          const float mixed = img[y * w + x] * (1.f - alpha) + c * alpha;
          img[y * w + x] = static_cast<uint8_t>(std::clamp(mixed, 0.f, 255.f));
        }
      }
    }
  }
}

void renderSyntheticHand(uint8_t* buf, int w, int h, float tx, float ty, float ix, float iy) {
  std::memset(buf, 28, static_cast<size_t>(w * h));
  drawDisc(buf, w, h, tx - 12.f, ty + 28.f, 15.f, 145, true);
  drawDisc(buf, w, h, ix - 8.f, iy + 30.f, 15.f, 145, true);
  drawDisc(buf, w, h, tx, ty, 10.f, 215, true);
  drawDisc(buf, w, h, ix, iy, 10.f, 235, true);
}

int runBenchmark(int totalFrames, float pinchThreshold) {
  SparsePinchFlowTracker tracker(kWorkW, kWorkH);
  std::printf("=== MicroHand Pinch Pure C++17 Benchmark (%dx%d, %d frames) ===\n",
              kWorkW, kWorkH, totalFrames);
  std::printf("Tracker RAM    : %.1f KB (zero external deps, zero heap alloc per frame)\n",
              static_cast<double>(tracker.bufferBytes()) / 1024.0);

  auto poseAt = [](float phase, float& tx, float& ty, float& ix, float& iy) {
    const float swayX = std::sin(phase * 0.45f) * 14.f;
    const float swayY = std::cos(phase * 0.35f) * 8.f;
    const float pinch = (std::sin(phase) * 0.5f + 0.5f);
    tx = 88.f + swayX + pinch * 18.f;
    ty = 104.f + swayY - pinch * 10.f;
    ix = 152.f + swayX - pinch * 20.f;
    iy = 72.f + swayY + pinch * 14.f;
  };

  float tx = 0.f, ty = 0.f, ix = 0.f, iy = 0.f;
  poseAt(0.f, tx, ty, ix, iy);
  uint8_t* buf = tracker.beginNextFrame();
  renderSyntheticHand(buf, kWorkW, kWorkH, tx, ty, ix, iy);
  tracker.commitNextFrame();
  tracker.applyAnchor({
      Vec2{tx / kWorkW, ty / kWorkH},
      Vec2{ix / kWorkW, iy / kWorkH},
      Vec2{(tx - 12.f) / kWorkW, (ty + 28.f) / kWorkH},
      Vec2{(ix - 8.f) / kWorkW, (iy + 30.f) / kWorkH},
  });
  tracker.step(1.f / 60.f);

  const auto start = std::chrono::steady_clock::now();
  double sumThumbErr = 0.0;
  double sumIndexErr = 0.0;
  int pinchHits = 0;
  int healthyFrames = 0;

  for (int i = 0; i < totalFrames; ++i) {
    const float phase = static_cast<float>(i + 1) * 0.08f;
    poseAt(phase, tx, ty, ix, iy);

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

int runDemoWeb(int port, float pinchThreshold, bool ascii) {
  SharedState state;
  std::thread httpThread([&] { runHttpServer(state, port); });

  SparsePinchFlowTracker tracker(kWorkW, kWorkH);
  auto poseAt = [](float p, float& tX, float& tY, float& iX, float& iY) {
    const float swayX = std::sin(p * 0.45f) * 14.f;
    const float swayY = std::cos(p * 0.35f) * 8.f;
    const float pinch = (std::sin(p) * 0.5f + 0.5f);
    tX = 88.f + swayX + pinch * 18.f;
    tY = 104.f + swayY - pinch * 10.f;
    iX = 152.f + swayX - pinch * 20.f;
    iY = 72.f + swayY + pinch * 14.f;
  };

  float phase = 0.f;
  float tx = 0.f, ty = 0.f, ix = 0.f, iy = 0.f;
  poseAt(phase, tx, ty, ix, iy);

  uint8_t* initBuf = tracker.beginNextFrame();
  renderSyntheticHand(initBuf, kWorkW, kWorkH, tx, ty, ix, iy);
  tracker.commitNextFrame();
  tracker.applyAnchor({
      Vec2{tx / kWorkW, ty / kWorkH},
      Vec2{ix / kWorkW, iy / kWorkH},
      Vec2{(tx - 12.f) / kWorkW, (ty + 28.f) / kWorkH},
      Vec2{(ix - 8.f) / kWorkW, (iy + 30.f) / kWorkH},
  });

  std::printf("=== MicroHand Pinch Live Demo Server ===\n");
  std::printf("Open in phone browser: http://127.0.0.1:%d\n", port);
  std::printf("Press Ctrl+C to stop.\n");
  std::fflush(stdout);

  auto printTs = std::chrono::steady_clock::now();
  int frames = 0;
  float fps = 60.f;

  while (state.running.load()) {
    const auto frameStart = std::chrono::steady_clock::now();
    applyPendingCommand(state, tracker);

    phase += 0.06f;
    poseAt(phase, tx, ty, ix, iy);

    uint8_t* nextBuf = tracker.beginNextFrame();
    renderSyntheticHand(nextBuf, kWorkW, kWorkH, tx, ty, ix, iy);
    tracker.commitNextFrame();

    const FlowResult res = tracker.step(1.f / 60.f);
    const double procMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStart).count();
    const float pinchRatio = tracker.computePinchRatio();
    const bool pinching = pinchRatio < pinchThreshold;

    publishFrame(state, tracker, pinchRatio, fps, static_cast<float>(procMs), res, pinching, false);

    ++frames;
    const auto now = std::chrono::steady_clock::now();
    const double printElapsed = std::chrono::duration<double>(now - printTs).count();
    if (printElapsed >= 0.25) {
      fps = static_cast<float>(frames / printElapsed);
      frames = 0;
      printTs = now;
      if (ascii) {
        renderAsciiPreview(tracker, fps, procMs, pinchRatio, res.healthy, pinching);
      } else {
        std::printf(
            "\rDEMO FPS:%5.1f | %4.2f ms | thumb:(%3.0f,%3.0f) | index:(%3.0f,%3.0f) | pinch:%3.0f%% %s  ",
            fps, procMs,
            tracker.outX[0] * 100.f, tracker.outY[0] * 100.f,
            tracker.outX[1] * 100.f, tracker.outY[1] * 100.f,
            std::min(100.f, pinchRatio * 100.f),
            pinching ? "[PINCH]" : "       ");
        std::fflush(stdout);
      }
    }

    const auto elapsed = std::chrono::steady_clock::now() - frameStart;
    if (elapsed < std::chrono::milliseconds(16)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(16) - elapsed);
    }
  }

  state.running.store(false);
  if (httpThread.joinable()) httpThread.join();
  return 0;
}

int runStdinStream(const Config& cfg) {
  const bool isRgb = cfg.stdinRgb;
  const size_t frameBytes = static_cast<size_t>(cfg.stdinW * cfg.stdinH) * (isRgb ? 3u : 1u);
  std::vector<uint8_t> raw(frameBytes);
  SparsePinchFlowTracker tracker(kWorkW, kWorkH);
  tracker.autoSeedDefault();

  SharedState state;
  std::thread httpThread;
  if (cfg.webEnabled) {
    httpThread = std::thread([&] { runHttpServer(state, cfg.webPort); });
    std::printf("Live color viewer ready: http://127.0.0.1:%d\n", cfg.webPort);
  }

  std::printf("Reading raw %s %dx%d frames from stdin (stale-frame drain enabled)...\n",
              isRgb ? "RGB24" : "GRAY", cfg.stdinW, cfg.stdinH);
  std::fflush(stdout);

  auto prevTs = std::chrono::steady_clock::now();
  auto printTs = prevTs;
  int frames = 0;
  float fps = 0.f;

  while (readLatestFrame(raw.data(), frameBytes)) {
    const auto now = std::chrono::steady_clock::now();
    const float dt = std::chrono::duration<float>(now - prevTs).count();
    prevTs = now;

    if (cfg.webEnabled) applyPendingCommand(state, tracker);

    const auto t0 = std::chrono::steady_clock::now();
    if (isRgb) {
      tracker.ingestRgb(raw.data(), cfg.stdinW, cfg.stdinH, cfg.mirror);
    } else {
      tracker.ingestGray(raw.data(), cfg.stdinW, cfg.stdinH, cfg.mirror);
    }
    const FlowResult res = tracker.step(dt);
    const double procMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const float pinchRatio = tracker.computePinchRatio();
    const bool pinching = pinchRatio < cfg.pinchThreshold;

    if (cfg.webEnabled) {
      publishFrame(state, tracker, pinchRatio, fps, static_cast<float>(procMs), res, pinching, isRgb);
    }

    ++frames;
    const double printElapsed = std::chrono::duration<double>(now - printTs).count();
    if (printElapsed >= (cfg.ascii ? 0.1 : 0.25)) {
      fps = static_cast<float>(frames / printElapsed);
      frames = 0;
      printTs = now;
      if (cfg.ascii) {
        renderAsciiPreview(tracker, fps, procMs, pinchRatio, res.healthy, pinching);
      } else {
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
  }

  state.running.store(false);
  if (httpThread.joinable()) httpThread.join();
  std::printf("\nStream ended.\n");
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  const Config cfg = parseArgs(argc, argv);

  if (cfg.demoWeb) {
    return runDemoWeb(cfg.webPort, cfg.pinchThreshold, cfg.ascii);
  }
  if (cfg.stdinGray || cfg.stdinRgb) {
    return runStdinStream(cfg);
  }
  return runBenchmark(cfg.benchFrames, cfg.pinchThreshold);
}
