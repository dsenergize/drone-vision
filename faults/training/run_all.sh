#!/usr/bin/env bash
# Rebuild everything: download, audit, split, train, export, evaluate.
#
#   bash faults/training/run_all.sh open     WORK_FOLDER     # the model in faults/models
#   bash faults/training/run_all.sh research WORK_FOLDER     # adds PVF-10: non-commercial research only
#
# Needs: pip install -r faults/requirements-train.txt, about 8 GB of disk, 8 GB of memory.
# Four CPU cores take about 1.5 hours per track. It can be stopped and run again.
# WORK_FOLDER must lie outside the repository: datasets are never committed.
set -euo pipefail
track=${1:?open or research}; work=${2:?work folder outside the repository}
case $track in open|research) ;; *) echo "first argument: open or research" >&2; exit 2;; esac
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$work"; work=$(cd "$work" && pwd)
case "$work/" in "$repo"/*) echo "the work folder must be outside the repository" >&2; exit 2;; esac
cd "$repo"
py=${PYTHON:-python3}
seeds=${SEEDS:-"0 1"}
get() { [ -s "$2" ] || { curl -fL --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
check() { echo "$2  $1" | sha256sum -c --quiet -; }

get https://zenodo.org/api/records/23942610/files/uavpv_R1_core_01.zip/content "$work/vn_core.zip"
get https://zenodo.org/api/records/20860870/files/PV_Fault_Classification_Dataset.zip/content "$work/suas.zip"
check "$work/vn_core.zip" 36be3d6e69f72d6c49bdf3b251cff67cf25064a71670ecf1c8f908e16c9feb80
check "$work/suas.zip" 2fa3ed0f5be5fe9200334a4f697c55fe5c15aa74b0f4f767f69634d785b73488
$py faults/training/data.py --data "$work" --work "$work"
for farm in TNDL BIM2 TT TN19; do
  [ -s "$work/vn_$farm.npz" ] || $py -m faults.training.vietnam --zip "$work/vn_core.zip" --work "$work" --farms $farm --procs 4
done
extra=()
if [ "$track" = research ]; then
  get https://media.githubusercontent.com/media/wangbobby1026/PVF-Dataset/master/PVF-10.zip "$work/pvf10.zip"
  check "$work/pvf10.zip" 5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189
  extra=(--pvf10 "$work/pvf10.zip")
fi
$py -m faults.training.sources --work "$work" "${extra[@]}"
runs=()
for s in $seeds; do
  runs+=("${track}_s$s")
  [ -s "$work/${track}_s$s/config.json" ] || $py faults/training/train.py --work "$work" --config "$track" --seed "$s"
done
if [ "$track" = open ]; then out=faults/models; data=("InfraredSolarModules (MIT)" "Vietnamese UAV dataset, plant TN19 (CC BY 4.0)")
else out=$work; data=("InfraredSolarModules (MIT)" "Vietnamese UAV dataset, plant TN19 (CC BY 4.0)" "PVF-10 (non-commercial research only)"); fi
$py faults/training/export.py --work "$work" --runs "${runs[@]}" --name "$track-thermal" --out "$out" --data "${data[@]}"
$py -m faults.training.evaluate --work "$work" --model "$out/$track-thermal.onnx" --suas "$work/suas.zip" --out "$work/results-$track.json"
echo "done: $out/$track-thermal.onnx and $work/results-$track.json"
