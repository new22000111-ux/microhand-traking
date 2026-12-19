#!/usr/bin/env bash
set -euo pipefail

# MicroHand Pinch C++ — One-Command Termux Installer & Runner
# Usage (after pushing repo to GitHub):
#   curl -sSL https://raw.githubusercontent.com/<USER>/<REPO>/main/native-cpp/install-termux.sh | bash

REPO_URL="${MICROHAND_REPO:-}"
INSTALL_DIR="${HOME}/microhand-pinch"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SOURCE_ARG="${1:---bench}"

echo "=== MicroHand Pinch C++ Installer (Termux / Linux) ==="

if command -v pkg >/dev/null 2>&1; then
  echo "[1/4] Installing lightweight Termux build packages..."
  pkg update -y
  pkg install -y clang cmake make pkg-config opencv curl git
elif command -v apt-get >/dev/null 2>&1; then
  echo "[1/4] Installing lightweight Linux build packages..."
  sudo apt-get update -y
  sudo apt-get install -y g++ cmake make pkg-config libopencv-dev curl git
else
  echo "[!] Unsupported package manager. Install clang/g++, cmake, make, opencv, curl, git manually."
  exit 1
fi

echo "[2/4] Fetching project source..."
if [ -n "$REPO_URL" ]; then
  if [ -d "${INSTALL_DIR}/.git" ]; then
    git -C "${INSTALL_DIR}" pull --ff-only
  else
    git clone --depth 1 "${REPO_URL}" "${INSTALL_DIR}"
  fi
  SRC_DIR="${INSTALL_DIR}/native-cpp"
elif [ -f "./CMakeLists.txt" ] && [ -f "./src/main.cpp" ]; then
  SRC_DIR="$(pwd)"
else
  echo "[!] Set MICROHAND_REPO=https://github.com/<USER>/<REPO>.git before running this script."
  echo "    Example:"
  echo "      curl -sSL https://raw.githubusercontent.com/YOUR_USER/YOUR_REPO/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/YOUR_USER/YOUR_REPO.git bash"
  exit 1
fi

echo "[3/4] Downloading hand_landmarker.task (FP16, cached)..."
mkdir -p "${SRC_DIR}/models"
if [ ! -f "${SRC_DIR}/models/hand_landmarker.task" ]; then
  curl -fL --progress-bar "${MODEL_URL}" -o "${SRC_DIR}/models/hand_landmarker.task" || \
    echo "[!] Model download skipped (continuing in pure C++ Optical Flow mode)."
fi

echo "[4/4] Building C++17 binary (safe -j2 cap for 2 GB RAM)..."
BUILD_JOBS=2
if command -v nproc >/dev/null 2>&1; then
  CPU_COUNT="$(nproc)"
  if [ "$CPU_COUNT" -lt 2 ]; then BUILD_JOBS=1; fi
fi

cmake -S "${SRC_DIR}" -B "${SRC_DIR}/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "${SRC_DIR}/build" -j "${BUILD_JOBS}"

echo ""
echo "Build complete! Running: ${SRC_DIR}/build/microhand_pinch ${SOURCE_ARG}"
echo "-------------------------------------------------------------------"
exec "${SRC_DIR}/build/microhand_pinch" ${SOURCE_ARG}
