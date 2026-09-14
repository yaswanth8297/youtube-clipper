#!/usr/bin/env bash
# ==============================================================================
# Oracle Cloud Always Free VM Setup Script for AI Clipper
# Target OS: Ubuntu 24.04 LTS (Ampere Arm64 A1 or x86_64)
# ==============================================================================

set -e

echo "=============================================================================="
echo "  ORACLE CLOUD ALWAYS FREE VM - AI CLIPPER SETUP (UBUNTU 24.04)"
echo "=============================================================================="

# 1. Update system packages and install prerequisites
echo "[1/6] Updating APT repositories and installing core packages..."
sudo apt update -y
sudo apt install -y \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
    git \
    curl \
    wget \
    cron \
    libgl1 \
    libglib2.0-0

# Verify FFmpeg installation
echo "FFmpeg Version: $(ffmpeg -version | head -n 1)"

# 2. Configure project directory and python virtual environment
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

echo "[2/6] Setting up Python virtual environment in $APP_DIR/.venv..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

source .venv/bin/activate

# Upgrade pip, wheel, and setuptools
pip install --upgrade pip setuptools wheel

# 3. Install Python dependencies
echo "[3/6] Installing Python dependencies from requirements.txt..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    pip install \
        yt-dlp \
        faster-whisper \
        librosa \
        numpy \
        requests \
        google-genai \
        python-dotenv \
        google-api-python-client \
        google-auth-oauthlib \
        google-auth-httplib2 \
        opencv-python-headless \
        apscheduler
fi

# Ensure latest yt-dlp release (for YouTube cipher and format updates)
echo "[4/6] Updating yt-dlp to latest release..."
pip install --upgrade yt-dlp

# Create required operational directories
mkdir -p downloads output scratch models

# 4. Configure Cron Job for 18:00 IST Daily Execution
echo "[5/6] Configuring daily cron schedule..."
CURRENT_TZ=$(timedatectl show --property=Timezone --value 2>/dev/null || echo "UTC")
echo "System Timezone: $CURRENT_TZ"

# 18:00 IST (UTC+5:30) is 12:30 UTC.
if [ "$CURRENT_TZ" = "Asia/Kolkata" ]; then
    CRON_SCHEDULE="0 18 * * *"
    echo "Using IST local time schedule: $CRON_SCHEDULE (18:00 IST)"
else
    CRON_SCHEDULE="30 12 * * *"
    echo "Using UTC time schedule: $CRON_SCHEDULE (equivalent to 18:00 IST)"
fi

CRON_CMD="cd $APP_DIR && $APP_DIR/.venv/bin/python daily_autopilot.py --check-now --max-shorts 5 --privacy public >> $APP_DIR/autopilot.log 2>&1"
CRON_JOB="$CRON_SCHEDULE $CRON_CMD"

# Remove existing autopilot cron entry and install clean schedule
(crontab -l 2>/dev/null | grep -v "daily_autopilot.py" ; echo "$CRON_JOB") | crontab -

sudo systemctl enable cron
sudo systemctl start cron

# 5. Verify credentials (.env, client_secrets.json / client_secret.json, token.json / token.pickle)
echo "[6/6] Verifying project credentials and configuration files..."
CREDS_OK=true

# Check .env
if [ -f "$APP_DIR/.env" ]; then
    echo "  [✓] .env found"
    if grep -q "GEMINI_API_KEY" "$APP_DIR/.env"; then
        echo "      - GEMINI_API_KEY present"
    else
        echo "      - WARNING: GEMINI_API_KEY not found in .env"
    fi
else
    echo "  [✗] MISSING: $APP_DIR/.env"
    CREDS_OK=false
fi

# Check Google OAuth client secrets
if [ -f "$APP_DIR/client_secrets.json" ]; then
    echo "  [✓] client_secrets.json found"
elif [ -f "$APP_DIR/client_secret.json" ]; then
    echo "  [✓] client_secret.json found"
else
    echo "  [✗] MISSING: client_secrets.json (or client_secret.json)"
    CREDS_OK=false
fi

# Check YouTube OAuth token
if [ -f "$APP_DIR/token.json" ]; then
    echo "  [✓] token.json found"
elif [ -f "$APP_DIR/token.pickle" ]; then
    echo "  [✓] token.pickle found"
else
    echo "  [✗] MISSING: token.json (or token.pickle)"
    CREDS_OK=false
fi

echo ""
echo "=============================================================================="
echo "  SETUP & CONFIGURATION REPORT"
echo "=============================================================================="
echo "  * Project Directory  : $APP_DIR"
echo "  * Python Virtualenv  : $APP_DIR/.venv"
echo "  * Cron Job Active    : $CRON_SCHEDULE"
echo "  * Cron Command       : $CRON_CMD"
echo "  * Log Output         : $APP_DIR/autopilot.log"
echo "  * Processed Log File : $APP_DIR/processed_videos.txt"
echo "=============================================================================="

if [ "$CREDS_OK" = false ]; then
    echo ""
    echo "⚠️  ACTION REQUIRED: Missing credentials detected!"
    echo "Please upload your local credential files to this Oracle Cloud VM:"
    echo ""
    echo "Run this command from your local machine:"
    echo "  scp .env client_secret.json token.pickle ubuntu@<VM_PUBLIC_IP>:$APP_DIR/"
    echo ""
else
    echo ""
    echo "✅ All credentials and configuration files verified successfully!"
    echo ""
    echo "To test the pipeline immediately, run:"
    echo "  source .venv/bin/activate"
    echo "  python daily_autopilot.py --check-now --max-shorts 1 --privacy private"
    echo ""
    echo "To start continuous background scheduler:"
    echo "  python daily_autopilot.py --schedule-time 18:00"
    echo ""
fi
