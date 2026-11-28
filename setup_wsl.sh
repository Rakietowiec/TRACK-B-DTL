#!/usr/bin/env bash
# One-time setup in WSL: system tools, the virtual environment, the libraries, the data, and the
# reader check. Run it from the repository folder:
#
#     bash setup_wsl.sh                      # finds the zip in your Windows Downloads folder
#     bash setup_wsl.sh /path/to/the.zip     # or say where it is
#
# Safe to run again: each step is skipped if it's already done.
set -euo pipefail
cd "$(dirname "$0")"
REPO="$(pwd)"
echo "Repository: $REPO"

# 1. System tools: Python's virtual environments, pip, unzip (asks for your password once).
need=()
for p in python3-venv python3-pip unzip; do
  dpkg -s "$p" >/dev/null 2>&1 || need+=("$p")
done
if [ ${#need[@]} -gt 0 ]; then
  echo "Installing: ${need[*]}"
  sudo apt update && sudo apt install -y "${need[@]}"
else
  echo "System tools already installed"
fi

# 2. The virtual environment, in the WSL home (Linux environments run badly from a Windows folder).
VENV="$HOME/.venvs/dtl"
if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating the virtual environment at $VENV"
  mkdir -p "$HOME/.venvs"
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip -q
"$VENV/bin/python" -m pip install -r requirements.txt -q
"$VENV/bin/python" -c "import numpy, pandas, pyarrow, scipy; print('libraries: numpy', numpy.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__, '| scipy', scipy.__version__)"

# 3. The data, unzipped into data/ (ignored by git, so it is never uploaded).
ZIP="${1:-}"
if [ -z "$ZIP" ]; then
  WINUSER="$(printf '%s' "$REPO" | sed -n 's#^/mnt/c/Users/\([^/]*\)/.*#\1#p')"
  ZIP="/mnt/c/Users/${WINUSER:-pdwan}/Downloads/DTL_phase2_problems_data.zip"
fi
if [ -d data/DTL_phase2_data/track_b ]; then
  echo "Data already unpacked in data/"
elif [ -f "$ZIP" ]; then
  mkdir -p data
  unzip -q "$ZIP" -d data -x "__MACOSX/*"
  echo "Unpacked $ZIP into data/"
else
  echo "Couldn't find the data zip at: $ZIP"
  echo "Run again with its path:  bash setup_wsl.sh /mnt/c/Users/<you>/<folder>/DTL_phase2_problems_data.zip"
  exit 1
fi

# 4. If git is used from WSL on this folder, don't treat Windows file permissions as changes.
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git config core.fileMode false
fi

# 5. Check that pyarrow reads exactly the values the first scan used.
"$VENV/bin/python" tests/check_reader.py data/DTL_phase2_data/track_b

echo
echo "Done. In every new terminal, start with:  source ~/.venvs/dtl/bin/activate"
