#!/bin/zsh
# Entrena la escala grande en tandas de 25 min hasta que no quede nada por entrenar.
# Cada tanda retoma desde checkpoints_grande/. Úsalo con la Mac despierta:
#   caffeinate -d -i -s ./bucle_grande.sh
# Bitácora: checkpoints_grande/entrenar_grande.log (la última tanda en ult_grande.log).
cd "${0:A:h}"
mkdir -p checkpoints_grande
LOG=checkpoints_grande/entrenar_grande.log
ULT=checkpoints_grande/ult_grande.log
fallos=0
for i in $(seq 1 200); do
  echo "=== tanda $i $(date) ===" >> $LOG
  ESCALA=grande ../.venv/bin/python entrenar.py --max-minutos 25 > $ULT 2>&1
  rc=$?
  cat $ULT >> $LOG
  echo "rc=$rc" >> $LOG
  if [ $rc -ne 0 ]; then
    fallos=$((fallos+1))
    [ $fallos -ge 3 ] && { echo "=== 3 FALLOS SEGUIDOS ===" >> $LOG; exit 1; }
  else
    fallos=0
  fi
  if [ $rc -eq 0 ] && ! grep -qE "época|guardada|agotado|retomando" $ULT; then
    echo "=== TERMINADO ===" >> $LOG; exit 0
  fi
done
