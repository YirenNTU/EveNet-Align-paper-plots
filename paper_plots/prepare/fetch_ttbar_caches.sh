#!/usr/bin/env bash
# Download the K1/DDIM20 validation caches of the ttbar scorecard arms (for prepare/compute_fpd.py and the
# optional prepare/export_ttbar_mae.py). Read-only; run on the Mac (uses the NERSC OpenSSH identity in place).
#
#   bash prepare/fetch_ttbar_caches.sh DOWNLOAD_DIR          # the arms the scorecard draws
#   bash prepare/fetch_ttbar_caches.sh DOWNLOAD_DIR --all    # also the step-38 PIDM arms
#
# Only the top-level metadata and the validation partition (cache/validation/) are copied; refit folders also
# hold the classifier's training rollouts (cache/train/), which are large and not needed. Arms that already have
# REMOTE_SOURCE.txt (written after a finished copy) are skipped, so the script can be rerun after an interruption.
# The pretrained DGPO draw and DGPO 30/70 hybrid step 7300 come from the local matched-mg5-k1.npz bundle.
# compute_fpd.py checks every arm against the prediction hashes recorded by the method comparison
# (velocity60: against the file hashes recorded by the step-60 study).
set -euo pipefail
dest=${1:?usage: fetch_ttbar_caches.sh DOWNLOAD_DIR [--all]}
mkdir -p "$dest"
root=/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar
ssh_cmd='ssh -T -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=10 -i /Users/yirenwu/.ssh/nersc'
host=yiren@perlmutter.nersc.gov

arms=(
  "pidm0      $root/ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01/validation/step-000000"
  "classifier $root/paper-ttbar-classifier-only-refit500-batch2048-k6-epoch115-run-01/validation/step-003050"
  "truth      $root/paper-ttbar-p4-uniform70-winner30-reference500-epoch115-run-02/validation/step-003750"
  "b1         $root/ttbar-cartesian-p4-b1-p4-0p01-single-gpu-run-01/validation/epoch-037"
  "c2         $root/ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01/validation/step-000060"
  "velocity60 $root/ttbar-velocity-classifier-only-bce0p01-refit1-run-01/validation/step-000060"
)
if [[ "${2:-}" == "--all" ]]; then
  arms+=(
    "velocity   $root/ttbar-velocity-classifier-only-bce0p01-refit1-run-01/refits/step-000038"
    "c2_common  $root/ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01/refits/step-000038"
  )
fi

# 1) check every source exists and is complete before copying anything
for entry in "${arms[@]}"; do
  read -r arm src <<<"$entry"
  [[ -f "$dest/$arm/REMOTE_SOURCE.txt" ]] && { echo "have    $arm"; continue; }
  $ssh_cmd "$host" "test -f '$src/CACHE_COMPLETE.json'" \
    && echo "ok      $arm  $src" || { echo "MISSING $arm  $src (find the cache and edit this list)"; exit 1; }
done

# 2) copy metadata + validation partition only
for entry in "${arms[@]}"; do
  read -r arm src <<<"$entry"
  [[ -f "$dest/$arm/REMOTE_SOURCE.txt" ]] && continue
  rsync -a -e "$ssh_cmd" --include='/*.json' --include='/cache/' --include='/cache/validation/***' --exclude='*' \
    "$host:$src/" "$dest/$arm/"
  echo "$src" > "$dest/$arm/REMOTE_SOURCE.txt"
  echo "done    $arm"
done
echo "all arms in $dest"
