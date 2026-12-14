#!/bin/bash
# Run from any directory after preparing both sets of pinned inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python scripts/inputs.py --cache experiment
python scripts/probes.py
mkdir -p runs
out=$(mktemp -d "$root/runs/replay.XXXXXXXX")
echo "Writing a new run to $out"
mkdir -p "$out"/{direct,data,translation}
cp experiment/*.py "$out/"
cp experiment/direct/{*.py,protocol.md,freeze.sh,selected.txt,lock.sha256} "$out/direct/"
cp experiment/data/{*.json,*.parquet} "$out/data/"
cp experiment/translation/*.json "$out/translation/"
ln -s "$root/experiment/model" "$out/model"
cd "$out"
export PYTHONPATH=.
python direct/setup_data.py
shasum -a 256 -c direct/lock.sha256
python direct/run.py
shasum -a 256 direct/base-*.json > direct/baseline.sha256
python mt_geometry.py
python mt_edit.py
python direct/probe.py
python direct/echo.py
python direct/heads.py
python direct/anchor.py
if [[ "${TRIALS:-0}" == 1 ]]; then
 python direct/phase1.py 0 1 1.6_start 1_att 1_lex
 python direct/edit.py 0 1.6_lex 2_att_lex 2.4_start_lex 2.4_lex
 python direct/edit.py 1_echo_lex 1.6_echo_lex 1_hybrid_lex 1_echo_light
 python direct/ablate.py 1_gain1.6_lex 1_gain2_one_lex 1_gain0_one_lex 1_echo_gain1.6_lex 1_gain2.2_lex 0_lex
 python direct/ablate.py 1_pin1_lex 1_pin1_gain1.5_lex 1_echo_pin1_lex 1_echo_pin1_gain1.5_lex 1_pin0.5_gain1.5_lex
 python direct/ablate.py 1_full_lex 1_echo_full_lex 0.6_echo_full_lex 1_echo_full_gain1.3_lex
fi
python direct/edit.py "$(cat direct/selected.txt)"
bash direct/freeze.sh
python direct/build.py
python direct/final.py
if [[ "${TRIALS:-0}" == 1 ]]; then python direct/analysis.py validation; fi
python direct/analysis.py test
python direct/novelty.py
python direct/markers.py
python direct/review_html.py
python direct/translate.py < direct/everyday.txt > direct/everyday-output.txt
echo "Compare $out/direct/test-results.json to $root/experiment/direct/test-results.json"
