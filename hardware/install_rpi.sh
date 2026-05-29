#!/bin/bash
# BamboID — first-time setup on a fresh Raspberry Pi 5.
# Copy the project to ~/thesis/app on the RPi, then run:
#   bash ~/thesis/app/install_rpi.sh

set -e

echo "========================================="
echo "  BamboID Setup"
echo  

# ── 1. System packages ─────────────────────────────────────────────────
echo ""
echo "[1/3] Installing system packages..."
sudo apt update -y
sudo apt install -y \
    python3-picamera2 \
    python3-pyqt5 \
    python3-pyqt5.qtopengl \
    python3-numpy \
    qtvirtualkeyboard-plugin \
    qml-module-qtquick-layouts \
    qml-module-qtquick2 \
    qml-module-qt-labs-folderlistmodel

# ── 2. Data directories ────────────────────────────────────────────────
echo ""
echo "[2/3] Creating data directories..."
mkdir -p ~/Pictures/bamboid
mkdir -p ~/.local/share/bamboid

# ── 3. Make scripts executable ────────────────────────────────────────
echo ""
echo "[3/3] Setting permissions..."
chmod +x ~/thesis/app/start_bamboo.sh
chmod +x ~/thesis/app/start_camera.sh 2>/dev/null || true

echo ""
echo "========================================="
echo "  Setup complete!"
echo "  Launch with:  bash ~/thesis/app/start_bamboo.sh"
echo "========================================="
