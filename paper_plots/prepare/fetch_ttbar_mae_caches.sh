#!/usr/bin/env bash
# Download the K1/DDIM20 validation caches needed for the per-event MAE columns of the ttbar scorecard.
# Read-only; run on the Mac (uses the NERSC OpenSSH identity in place). About 20 MB per arm.
#
#   bash prepare/fetch_ttbar_mae_caches.sh /path/to/download_dir
#
# The pretrained DGPO draw (dgpo0) and DGPO 30/70 hybrid step 7300 come from the local
# matched-mg5-k1.npz bundle and are not downloaded. Every downloaded arm is checked later by
# export_ttbar_mae.py against the candidates_sha256 recorded in data/ttbar/ablation/method-comparison-provenance.json.
set -euo pipefail
dest=${1:?usage: fetch_ttbar_mae_caches.sh DOWNLOAD_DIR}
mkdir -p "$dest"
root=/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar
ssh_cmd='ssh -T -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=10 -i /Users/yirenwu/.ssh/nersc'
host=yiren@perlmutter.nersc.gov

# arm id (as in methods-comparison.csv) -> remote cache directory
arms=(
  "pidm0      $root/ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01/validation/step-000000"
  "classifier $root/paper-ttbar-classifier-only-refit500-batch2048-k6-epoch115-run-01/validation/step-003050"
  "truth      $root/paper-ttbar-p4-uniform70-winner30-reference500-epoch115-run-02/validation/step-003750"
  "b1         $root/ttbar-cartesian-p4-b1-p4-0p01-single-gpu-run-01/validation/epoch-037"
  "velocity   $root/ttbar-velocity-classifier-only-bce0p01-refit1-run-01/refits/step-000038"
  "c2         $root/ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01/validation/step-000060"
  "c2_common  $root/ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01/refits/step-000038"
)

# 1) check every source exists and is complete before copying anything
for entry in "${arms[@]}"; do
  read -r arm src <<<"$entry"
  $ssh_cmd "$host" "test -f '$src/CACHE_COMPLETE.json'" \
    && echo "ok      $arm  $src" || { echo "MISSING $arm  $src (find the cache and edit this list)"; exit 1; }
done

# 2) copy
for entry in "${arms[@]}"; do
  read -r arm src <<<"$entry"
  rsync -a -e "$ssh_cmd" "$host:$src/" "$dest/$arm/"
  echo "$src" > "$dest/$arm/REMOTE_SOURCE.txt"
done
echo "done -> $dest"
