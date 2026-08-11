#!/bin/bash
# Pack the code the farm boxes need and push it to S3.
#
#   bash pack_code.sh            -> s3://<bucket>/truestate/farm1/code.tar.gz
#   S3_CODE=truestate/farm2 bash pack_code.sh
#
# Contents, extracted at /opt on the box:
#   pokemon-showdown/     WITHOUT node_modules + dist. node_modules is macOS
#                         arm64 (esbuild ships a per-platform binary) so it is
#                         useless on linux/x86_64, and dist has to be rebuilt
#                         after `npm ci` anyway. The box runs npm ci + node build.
#   foul-play/            WITHOUT .venv (the baked AMI has /opt/venv) and
#                         WITHOUT logs/ (129 MB of local ladder logs).
#   truestate/farm/       lane.py / run_farm.py / server.sh.
#   valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin   the champion net.
set -euo pipefail
ROOT="/Users/sallyliu/pokemon-fast-bot"
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
S3_CODE="${S3_CODE:-truestate/farm1}"
TAR="${TAR:-$(mktemp -d)/code.tar.gz}"

cd "$ROOT"
# COPYFILE_DISABLE + --no-mac-metadata are load-bearing. Every file in the repo
# carries a com.apple.provenance xattr, and bsdtar encodes xattrs as AppleDouble
# `._name` members. macOS `tar t` hides them (it merges them back into xattrs),
# but GNU tar on the box extracts them as literal `._items.ts` files -- and
# esbuild then tries to parse 364 of them and kills `node build`.
# PS_SRC: which Showdown checkout the farm ships. Default = the LATEST upstream
# clone (freshest randbats team generator, Sally's requirement 2026-08-09); it
# is packed INTO the tar under the name `pokemon-showdown/` so nothing on the
# box changes. The pinned pokemon-showdown/ stays reserved for the conformance
# loop's ground truth (version skew there would read as false findings).
PS_SRC="${PS_SRC:-pokemon-showdown-latest}"
COPYFILE_DISABLE=1 tar czf "$TAR" --no-mac-metadata \
  --exclude='._*' \
  --exclude='.git' --exclude='.venv' --exclude='node_modules' \
  --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.DS_Store' \
  --exclude="$PS_SRC/dist" --exclude="$PS_SRC/logs" \
  --exclude="$PS_SRC/databases" --exclude="$PS_SRC/config/config.js" \
  --exclude='foul-play/logs' --exclude='foul-play/.env' \
  -s ",^$PS_SRC,pokemon-showdown," \
  "$PS_SRC" foul-play truestate/farm \
  valuenet/m4_artifacts/valuenet_v6ref_nopuct.bin

# Fail loud. This has to go through python's tarfile: macOS `tar -t` silently
# re-merges AppleDouble members back into xattrs and reports a clean listing, so
# bsdtar cannot see its own mistake (and rejects --no-mac-metadata in -t mode).
python3 - "$TAR" <<'PYEOF'
import sys, tarfile
names = tarfile.open(sys.argv[1]).getnames()
bad = [n for n in names if "/._" in n or n.startswith("._")]
if bad:
    sys.exit("pack_code: %d AppleDouble members, e.g. %s" % (len(bad), bad[:3]))
print("tarball ok: %d members, no AppleDouble" % len(names))
PYEOF

ls -lh "$TAR"
$AWS s3 cp "$TAR" "s3://$BUCKET/$S3_CODE/code.tar.gz"
echo "s3://$BUCKET/$S3_CODE/code.tar.gz"
