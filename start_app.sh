#!/usr/bin/env sh
# Sorani-HWord Recognizer - start the web application on Linux or macOS:  sh start_app.sh
cd "$(dirname "$0")" || exit 1
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
if ! "$PY" -c "import torch, torchvision, cv2, flask, rapidfuzz" 2>/dev/null; then
  echo "Some required packages are missing (PyTorch, OpenCV, Flask, RapidFuzz)."
  printf "Install them now into a private folder .venv (download of about 1 GB)? [y/N] "
  read -r answer
  case "$answer" in
    [yY]*) ;;
    *) echo "Nothing was installed. The app cannot start without these packages."; exit 1 ;;
  esac
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip     && .venv/bin/python -m pip install -r requirements.txt || exit 1
  PY=.venv/bin/python
fi
echo "Checking the trained weights ..."
"$PY" tools/download_weights.py || exit 1
exec "$PY" app.py --open "$@"
