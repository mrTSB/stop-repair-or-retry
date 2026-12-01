set -uo pipefail
J=$(basename $OUT); [ -f /out/jobs/$J.d/DONE ] && { echo already done; exit 0; }
[ -d /out/jobs/$J.d/store ] && cp -rn /out/jobs/$J.d/. $OUT/ 2>/dev/null
cp $SRC/*.py $ROOT/runs/extensions/
$PY scripts/reproduction/run.py runs/extensions/ablate.py > $OUT/ablate.txt 2>&1
rc=$?; echo "rc=$rc"; [ $rc = 0 ] && touch $OUT/DONE
