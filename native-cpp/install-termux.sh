#!/usr/bin/env bash
set -euo pipefail

# MicroHand Pinch C++17 — Zero-Dependency Termux Installer & Runner
# Compiles in ~1 second using ONLY clang (no OpenCV, no x11-repo, no CMake needed).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/new22000111-ux/microhand-traking/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/new22000111-ux/microhand-traking.git bash
# Pass optional args after `bash -s --`, e.g. `--demo-web 8090`

REPO_URL="${MICROHAND_REPO:-}"
INSTALL_DIR="${HOME}/microhand-pinch"
if [ "$#" -gt 0 ]; then
  RUN_ARGS=("$@")
else
  RUN_ARGS=(--bench)
fi

echo "=== MicroHand Pinch C++17 Installer (Zero-Dep Termux / Linux) ==="

CXX=""
if command -v pkg >/dev/null 2>&1; then
  echo "[1/3] Installing minimal Termux packages (clang, curl, git)..."
  pkg update -y
  pkg install -y clang curl git
  CXX="clang++"
elif command -v apt-get >/dev/null 2>&1; then
  echo "[1/3] Installing minimal Linux packages (g++, curl, git)..."
  sudo apt-get update -y
  sudo apt-get install -y g++ curl git
  CXX="g++"
else
  if command -v clang++ >/dev/null 2>&1; then
    CXX="clang++"
  elif command -v g++ >/dev/null 2>&1; then
    CXX="g++"
  else
    echo "[!] Unsupported package manager. Install clang++ or g++, curl, and git manually."
    exit 1
  fi
fi

echo "[2/3] Fetching project source..."
if [ -n "$REPO_URL" ]; then
  if [ -d "${INSTALL_DIR}/.git" ]; then
    git -C "${INSTALL_DIR}" pull --ff-only
  else
    git clone --depth 1 "${REPO_URL}" "${INSTALL_DIR}"
  fi
  SRC_DIR="${INSTALL_DIR}/native-cpp"
elif [ -f "./src/main.cpp" ]; then
  SRC_DIR="$(pwd)"
else
  echo "[!] Set MICROHAND_REPO=https://github.com/<USER>/<REPO>.git before running this script."
  echo "    Example:"
  echo "      curl -fsSL https://raw.githubusercontent.com/new22000111-ux/microhand-traking/main/native-cpp/install-termux.sh | MICROHAND_REPO=https://github.com/new22000111-ux/microhand-traking.git bash"
  exit 1
fi

echo "[3/3] Compiling zero-dependency C++17 binary (~1s, minimal RAM)..."
mkdir -p "${SRC_DIR}/build"
ARCH_FLAG=""
case "$(uname -m)" in
  aarch64|arm64) ARCH_FLAG="-march=armv8-a+simd" ;;
esac

if [ -n "$ARCH_FLAG" ]; then
  "${CXX}" -O3 -std=c++17 -DNDEBUG -fno-exceptions -ffast-math -pthread "${ARCH_FLAG}" \
    "${SRC_DIR}/src/main.cpp" -o "${SRC_DIR}/build/microhand_pinch" -lm || \
  "${CXX}" -O3 -std=c++17 -DNDEBUG -fno-exceptions -ffast-math -pthread \
    "${SRC_DIR}/src/main.cpp" -o "${SRC_DIR}/build/microhand_pinch" -lm
else
  "${CXX}" -O3 -std=c++17 -DNDEBUG -fno-exceptions -ffast-math -pthread \
    "${SRC_DIR}/src/main.cpp" -o "${SRC_DIR}/build/microhand_pinch" -lm
fi

echo ""
echo "Build complete! Binary: ${SRC_DIR}/build/microhand_pinch"
echo "Running: ${SRC_DIR}/build/microhand_pinch ${RUN_ARGS[*]}"
echo "-------------------------------------------------------------------"
exec "${SRC_DIR}/build/microhand_pinch" "${RUN_ARGS[@]}"
