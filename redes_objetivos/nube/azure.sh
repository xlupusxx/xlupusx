#!/usr/bin/env bash
# Entrena la escala grande (64x64, Tiny ImageNet, redes anchas) en una máquina con GPU NVIDIA
# (Azure, u otra nube con Ubuntu) y la compara con el cerebro del ratón y del mono.
#
# En la máquina, por SSH:
#   curl -sL https://raw.githubusercontent.com/xlupusxx/xlupusx/claude/project-thread-5jhxqy/redes_objetivos/nube/azure.sh | bash
#
# Se puede volver a correr cuantas veces sea: retoma desde los checkpoints.
# El trabajo sigue aunque cierres la sesión SSH. Para ver cómo va:  tail -f ~/redes.log
set -euo pipefail

RAMA=claude/project-thread-5jhxqy
REPO=https://github.com/xlupusxx/xlupusx.git
DIR=$HOME/xlupusx

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo ">> No hay controlador de NVIDIA. Lo instalo y reinicio la máquina."
  echo ">> Cuando vuelva (1-2 min), conéctate otra vez por SSH y corre el mismo comando."
  sudo apt-get update -qq
  sudo apt-get install -y -qq ubuntu-drivers-common
  sudo ubuntu-drivers install --gpgpu
  sudo reboot
  exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv

sudo apt-get install -y -qq python3-venv git tmux >/dev/null
if [ ! -d "$HOME/venv" ]; then
  python3 -m venv "$HOME/venv"
fi
"$HOME/venv/bin/pip" install -q --upgrade pip
"$HOME/venv/bin/pip" install -q torch torchvision numpy matplotlib scipy pillow pandas xarray netCDF4 h5py

if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull -q origin "$RAMA"
else
  git clone -q -b "$RAMA" "$REPO" "$DIR"
fi

cat > "$HOME/trabajo.sh" <<'EOF'
set -e
cd "$HOME/xlupusx/redes_objetivos"
PY="$HOME/venv/bin/python"
export ESCALA=grande
echo "== Entrenamiento ($(date)) =="
$PY entrenar.py
echo "== Comparación entre redes ($(date)) =="
$PY comparar.py
$PY graficas.py
echo "== Cerebro: datos del ratón y del mono ($(date)) =="
$PY cerebro_datos.py
$PY comparar_cerebro.py
$PY graficas_cerebro.py
tar czf "$HOME/resultados_grande.tar.gz" resultados_grande figs_grande modelos_grande
echo "== LISTO ($(date)) =="
echo "Descarga desde tu computadora:  scp USUARIO@IP:~/resultados_grande.tar.gz ."
echo "Y luego APAGA la máquina desde el portal de Azure (Detener) para que no siga cobrando."
EOF

if tmux has-session -t redes 2>/dev/null; then
  echo ">> El trabajo ya está corriendo. Para verlo: tail -f ~/redes.log"
else
  tmux new-session -d -s redes "bash $HOME/trabajo.sh 2>&1 | tee -a $HOME/redes.log"
  echo ">> Trabajo iniciado. Para ver cómo va:  tail -f ~/redes.log   (Ctrl+C solo deja de mirar)"
fi
