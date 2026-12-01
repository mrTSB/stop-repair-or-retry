set -uo pipefail
J=$(basename $OUT); [ -f /out/jobs/$J.d/DONE ] && { echo already done; exit 0; }
if [ -d /out/jobs/$J.d/store ]; then cp -rn /out/jobs/$J.d/. $OUT/ 2>/dev/null
else mkdir -p $OUT/store && cp /out/jobs/09-always-review.d/store/*.jsonl $OUT/store/; fi
wc -l $OUT/store/*.jsonl
cp $SRC/*.py $ROOT/runs/extensions/
VARIANTS=full,never-review $PY scripts/reproduction/run.py runs/extensions/ablate.py > $OUT/ablate.txt 2>&1
rc=$?; echo "ablate rc=$rc"; [ $rc = 0 ] || exit $rc
$PY scripts/reproduction/run.py runs/extensions/grade_abl.py $OUT > $OUT/grade.txt 2>&1
rc=$?; echo "grade rc=$rc"; [ $rc = 0 ] && touch $OUT/DONE
