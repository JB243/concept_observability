#!/bin/bash
# Full pipeline of the Pilot-4 observability report. Run from anywhere; everything is written to $WORK.
#   export PILOT_ANNOT_DIR=/path/to/annotation   # contains metadata-Visium.csv and data_/<sample>_annot.h5ad (28 samples)
#   export WORK=/path/to/workdir                  # outputs: data3..data6, figs7, report/obs, pilot4_observability_events.csv
#   export PY=python                              # interpreter with scanpy, anndata, harmonypy, torch (CUDA), scipy, sklearn, matplotlib
#   export CUDA_VISIBLE_DEVICES=0                 # one GPU is enough (scripts use cuda:0)
#   export N_PROC=28                              # processes for 31_protocol.py (RAM heavy; lower if needed)
#   export SKIP_PROTOCOL=1                        # optional: reuse an existing data5/protocol.pkl (31_protocol.py is the slowest step)
#   export FROM=<stage>                           # optional: skip stages before this one (e.g. FROM=B)
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/src"; : "${PILOT_ANNOT_DIR:?}"; : "${WORK:?}"; PY=${PY:-python}; FROM=${FROM:-A}
mkdir -p "$WORK"/{data3,data4,data5,data6,figs7,logs}; cd "$WORK"; export PYTHONPATH="$SRC" PILOT_ANNOT_DIR
GROUPS_=(CTRL RZ BZ IZ FZ)
run() { echo "[$(date +%T)] $*"; "$@"; }
stage() { [[ "$FROM" > "$1" ]] && return 1 || return 0; }   # stage letters A..F, lexicographic
if stage A; then   # A. data and integration
  run $PY "$SRC/15_prep3.py"            > logs/15.log     # data3/all28.pkl      (per-sample U, V, graph, condition/patient)
  run $PY "$SRC/22_integrate.py"        > logs/22.log     # data4/all28_int.pkl, data4/int_meta.pkl  (group-wise + global Harmony)
fi
if stage B; then   # B. per-section protocol (Sections 5.1.4-5.1.5): lambda=3, rho_g
  [[ -n "${SKIP_PROTOCOL:-}" ]] || run $PY "$SRC/31_protocol.py" > logs/31.log   # data5/protocol.pkl  (slow: 28 processes)
  run $PY "$SRC/32_select.py"           > logs/32.log     # data5/select.pkl
fi
if stage C; then   # C. group-wise shared concepts (5.1.6)
  run $PY "$SRC/40_register.py"         > logs/40.log     # data6/reg.pkl
  for g in "${GROUPS_[@]}"; do run $PY "$SRC/44_jointgraph.py" $g > logs/44_$g.log; run $PY "$SRC/46_poscontrol.py" $g > logs/46_$g.log; done
  run $PY "$SRC/42_hull.py"             > logs/42.log
  run $PY "$SRC/45_certify.py"          > logs/45.log
  run $PY "$SRC/47_summary.py"          > logs/47.log     # data6/summary.pkl
fi
if stage D; then   # D. all 28 sections as one group (global Harmony embedding)
  $PY - <<'PY'
import pickle, os
S = pickle.load(open("data4/all28_int.pkl", "rb")); M = pickle.load(open("data4/int_meta.pkl", "rb"))["global"]; lab = M["lab"]
for s in S: m = lab == s; S[s]["U"] = M["U"][m]; S[s]["V"] = M["V"][m]
pickle.dump(S, open("data6/all_global.pkl", "wb")); pickle.dump({"ALL": {"samples": list(S.keys())}}, open("data6/reg_all.pkl", "wb"))
PY
  export PILOT_DATA=data6/all_global.pkl REGFILE=data6/reg_all.pkl TAG=_ALL GRPS=ALL
  run $PY "$SRC/44_jointgraph.py" ALL > logs/44_ALL.log; run $PY "$SRC/42_hull.py" > logs/42_ALL.log; run $PY "$SRC/46_poscontrol.py" ALL > logs/46_ALL.log
  run $PY "$SRC/45_certify.py" > logs/45_ALL.log; run $PY "$SRC/47_summary.py" > logs/47_ALL.log
  unset PILOT_DATA REGFILE TAG GRPS
fi
if stage E; then   # E. annotation of events, figures, event list, comparison
  run $PY "$SRC/51_persample.py"        > logs/51.log     # data6/persample_events.pkl
  for g in "${GROUPS_[@]}"; do run $PY "$SRC/52_group.py" $g > logs/52_$g.log; done
  TAG=_ALL PILOT_DATA=data6/all_global.pkl REGFILE=data6/reg_all.pkl run $PY "$SRC/52_group.py" ALL > logs/52_ALL.log
  run $PY "$SRC/56_sis_compare.py"      > logs/56.log     # data6/sis_compare.pkl
  run $PY "$SRC/55_figs_ann.py"         > logs/55.log     # figs7/d_,e_,f_ann_*.pdf
  run $PY "$SRC/53_report.py"           > logs/53.log     # figs7/a_,b_,c_*.pdf + report/obs/pilot4_observability_report.tex
  run $PY "$SRC/54_eventlist.py"        > logs/54.log     # pilot4_observability_events.csv
fi
if stage F; then   # F. PDF and check
  (cd report/obs && pdflatex -interaction=nonstopmode pilot4_observability_report.tex >/dev/null && pdflatex -interaction=nonstopmode pilot4_observability_report.tex >/dev/null)
  $PY "$SRC/verify.py"
fi
