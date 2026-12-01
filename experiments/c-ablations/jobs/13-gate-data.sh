set -uo pipefail
cp $SRC/*.py $ROOT/runs/extensions/
$PY scripts/reproduction/run.py runs/extensions/gate_data.py > $OUT/gate.txt 2>&1
rc=$?; echo "rc=$rc"; [ $rc = 0 ] && touch $OUT/DONE
