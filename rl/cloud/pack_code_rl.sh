#!/bin/bash
# Pack the code an rl1 box needs and push it to S3.
#
#   bash pack_code_rl.sh                 -> s3://<bucket>/truestate/rl1/code.tar.gz
#   S3_CODE=truestate/rl1/c4a bash pack_code_rl.sh
#
# Differences from farm1's pack_code.sh, all forced by net-vs-net play:
#   * the WHOLE truestate/ tree ships, not just farm/ -- the net needs model.py,
#     tensorize.py and vocab.json at inference time, and the box also harvests,
#     validates, tensorizes and (on the trainer) trains.
#   * ts_g500k.pt ships as the BC anchor / initial policy.
#   * rl/canary_games/ is EXCLUDED: 136 MB of local canary logs that no box needs.
set -euo pipefail
ROOT="/Users/sallyliu/pokemon-fast-bot"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-truestate/rl1}"
TAR="${TAR:-$(mktemp -d)/code.tar.gz}"
PS_SRC="${PS_SRC:-pokemon-showdown-latest}"

cd "$ROOT"
# COPYFILE_DISABLE + --no-mac-metadata: repo files carry com.apple.provenance
# xattrs, bsdtar encodes those as AppleDouble `._name` members, and esbuild on
# the box then tries to parse them and kills `node build`. See pack_code.sh.
COPYFILE_DISABLE=1 tar czf "$TAR" --no-mac-metadata \
  --exclude='._*' \
  --exclude='.git' --exclude='.venv' --exclude='node_modules' \
  --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.DS_Store' \
  --exclude="$PS_SRC/dist" --exclude="$PS_SRC/logs" \
  --exclude="$PS_SRC/databases" --exclude="$PS_SRC/config/config.js" \
  --exclude='foul-play/logs' --exclude='foul-play/.env' \
  --exclude='truestate/rl/canary_games' --exclude='truestate/runs' \
  -s ",^$PS_SRC,pokemon-showdown," \
  --exclude='poke-engine/target' \
  "$PS_SRC" foul-play truestate poke-engine \
  valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin \
  valuenet/m4_artifacts/valuenet_v6ref_nopuct.constants.json

python3 - "$TAR" <<'PYEOF'
import sys, tarfile
names = tarfile.open(sys.argv[1]).getnames()
bad = [n for n in names if "/._" in n or n.startswith("._")]
if bad:
    sys.exit("pack_code_rl: %d AppleDouble members, e.g. %s" % (len(bad), bad[:3]))
need = ["truestate/ts_g500k.pt", "truestate/vocab.json", "truestate/model.py",
        "truestate/tensorize.py", "truestate/harvest.py", "truestate/train.py",
        "truestate/tensorize_shards.py", "truestate/validate_shards.py",
        "truestate/duel.py", "truestate/rl/iterate.py",
        "truestate/farm/lane.py", "truestate/farm/run_farm.py",
        # The weights' constants sidecar. foul-play derives its path from the
        # .bin's (config.py: splitext(weights)[0] + ".constants.json"), and when
        # it is absent the engine runs on the CHAMPION's constants instead of
        # this net's -- silently. Shipping the .bin alone is a correctness bug,
        # not a size optimisation, so it is asserted here.
        "valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin",
        "valuenet/m4_artifacts/valuenet_v6ref_nopuct.constants.json",
        # The ENGINE SOURCE. A generation run that validates a merged engine must
        # BUILD that engine on the box; the AMI's baked wheel is whatever was
        # current when the AMI was baked (2026-08-11) and would silently generate
        # games under the OLD engine while claiming to validate the new one.
        # This is the same silent-staleness that produced R_MASK_VALID=0.0 in the
        # v7 cache run -- there, at least, a threshold caught it.
        "poke-engine/src/state.rs", "poke-engine/poke-engine-py/Cargo.toml"]
missing = [n for n in need if n not in names]
if missing:
    sys.exit("pack_code_rl: MISSING %s" % missing)
print("tarball ok: %d members, no AppleDouble, all rl1 essentials present" % len(names))
PYEOF

ls -lh "$TAR"
$AWS s3 cp "$TAR" "s3://$BUCKET/$S3_CODE/code.tar.gz"
echo "s3://$BUCKET/$S3_CODE/code.tar.gz"
