#!/usr/bin/env bash
# Rebuild the open model from public data, and the test sets. Never run this on the target computer.
#
#   pip install -r requirements-train.txt
#   bash training/build.sh WORK_DIR data      download and prepare (about 22 GB of downloads)
#   bash training/build.sh WORK_DIR train     train and export models/panels.onnx (resumes after a stop)
#   bash training/build.sh WORK_DIR test      measure on the held-out sets
#
# EXTRA_DATA="DIR:WEIGHT ..." with OUT=/somewhere/research-panels.onnx adds more folders in the same
# tile format (NAME.npy image, NAME.json {"polys": [[4 corners] ...], "ignore": []}), which is how a
# research model is made. Keep such weights out of this repository.
set -euo pipefail
W=$(mkdir -p "$1" && cd "$1" && pwd); STEP=${2:-all}
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python}
OUT=${OUT:-$HERE/../models/panels.onnx}
D=$W/data; L=$W/dl; mkdir -p "$D" "$L" "$W/runs"
Z=https://zenodo.org/api/records

get() { [ -s "$2" ] || { curl -fsSL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }

pvis() {  # station, output folder, options: download, cut tiles, delete the archive
  local s=$1 o=$2; shift 2
  [ -e "$D/$o/.$s" ] && return
  get "$Z/23886365/files/PVDataset_$s.zip/content" "$L/$s.zip"
  $PY -I "$HERE/prepare_pvis.py" "$L/$s.zip" "$D/$o" "$@"
  [ -n "${KEEP:-}" ] || rm "$L/$s.zip"; touch "$D/$o/.$s"
}

data() {
  # Sindos, thermal, CC BY 4.0
  get "$Z/16420123/files/Thermal%20PV%20Panel%20Detection%20Dataset%20for%20UAV%20Inspection.zip/content" "$L/sindos.zip"
  [ -d "$L/sindos" ] || $PY -I -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$L/sindos.zip" "$L/sindos"
  [ -d "$D/sindos" ] || $PY -I "$HERE/prepare_sindos.py" "$L/sindos" "$D/sindos"
  # PVIS-10K, RGB, CC BY 4.0: training stations
  pvis train_009 pvis_train --per-image 4
  pvis train_016 pvis_train --per-image 2 --every 2
  pvis train_029 pvis_train --per-image 2 --every 2
  pvis train_010 pvis_train --per-image 1 --random 2 --every 2
  KEEP=1 pvis train_018 pvis_train --per-image 2
  pvis train_018 pvis_bg --per-image 0 --random 3 --every 2
  pvis train_019 pvis_bg --per-image 1 --random 3 --every 3
  pvis train_017 pvis_more --per-image 1 --random 1 --every 4
  pvis train_020 pvis_more --per-image 1 --random 1 --every 4
  pvis train_034 pvis_more --per-image 1 --random 1 --every 4
  # validation and test stations, whole images seen from nearly straight above
  pvis train_033 pvis_val --whole --max-skew 0.15
  pvis test_024 pvis_test --whole --max-skew 0.15
  pvis test_030 pvis_test --whole --max-skew 0.15
  pvis test_022 pvis_test --whole --max-skew 0.15 --every 3
  pvis test_028 pvis_test --whole --max-skew 0.15 --every 2
  pvis test_031 pvis_test --whole --max-skew 0.15 --every 6
  # second test, stations opened only after version 2 was finished
  pvis test_005 pvis_test2 --whole --max-skew 0.15 --every 12
  pvis test_006 pvis_test2 --whole --max-skew 0.15 --every 12
  pvis test_032 pvis_test2 --whole --max-skew 0.15 --every 12
  # independent sources, test only
  get "$Z/24676653/files/data.zip/content" "$L/ostrava.zip"
  [ -d "$D/ostrava" ] || $PY -I "$HERE/prepare_ostrava.py" "$L/ostrava.zip" "$D/ostrava"
  [ -d "$D/india" ] || $PY "$HERE/prepare_india.py" "$D/india"
  get https://ndownloader.figshare.com/files/66172403 "$L/pvdv.zip"      # no licence stated: test only
  [ -d "$D/pvdv" ] || $PY -I "$HERE/prepare_pvdv.py" "$L/pvdv.zip" "$D/pvdv"
  # synthetic sites and the ImageNet encoder (Keras, Apache-2.0)
  $PY "$HERE/data.py" "$D/synth" 9000
  get https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v3/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5 "$L/encoder.h5"
  [ -s "$W/enc.pth" ] || $PY -I "$HERE/keras_encoder.py" "$L/encoder.h5" "$W/enc.pth"
}

train() {
  local extra=()
  for e in ${EXTRA_DATA:-}; do extra+=(--data "$e"); done
  local run=$W/runs/$(basename "$OUT" .onnx)
  $PY "$HERE/train.py" --out "$W/runs/synth" --data "$D/synth" --steps 5000 --stop-after 750 --init "$W/enc.pth"
  $PY "$HERE/train.py" --out "$run-1" --init "$W/runs/synth/last.pt" --steps 5000 \
    --data "$D/synth:0.25" --data "$D/pvis_train:0.3" --data "$D/pvis_bg:0.2" --data "$D/sindos/B:0.25" "${extra[@]}"
  $PY "$HERE/train.py" --out "$run" --init "$run-1/last.pt" --steps 6000 --lr 1e-3 \
    --data "$D/synth:0.2" --data "$D/pvis_train:0.22" --data "$D/pvis_bg:0.1" --data "$D/pvis_more:0.2" --data "$D/sindos/B:0.28" "${extra[@]}"
  mkdir -p "$(dirname "$OUT")"
  $PY "$HERE/export.py" "$run/last.pt" "$OUT"
}

measure() {
  $PY "$HERE/evaluate.py" --model "$OUT" --json "$W/results.json" --data sindos_C="$D/sindos/C" \
    --data pvis_test="$D/pvis_test" --data pvis_test2="$D/pvis_test2" --data ostrava="$D/ostrava" --data india="$D/india" --data pvdv="$D/pvdv"
}

case $STEP in
  data) data ;; train) train ;; test) measure ;; all) data; train; measure ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
