cp $SRC/*.py $ROOT/runs/extensions/
$PY scripts/reproduction/run.py runs/extensions/grade_abl.py /work/out/07-ablate-all > $OUT/grade.txt 2>&1; echo rc=$?
