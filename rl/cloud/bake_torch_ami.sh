#!/bin/bash
# Bake CPU torch into the farm AMI, so no future box pays the ~4 min install.
#
#   bash bake_torch_ami.sh                 # launch the bake box (step 1)
#   bash bake_torch_ami.sh --image <id>    # snapshot a stopped bake box (step 2)
#
# Every rl1 box needs torch (net-vs-net play) and installs it at boot today.
# At 8-14 gen boxes per fleet relaunch that is ~1 vCPU-hour of pip per launch
# and, worse, ~4 min of extra reclaim exposure on every single box.
#
# Two steps on purpose: the box installs torch and STOPS itself (on-demand
# default shutdown behaviour), and the image is taken from the stopped box --
# snapshotting a running box needs --no-reboot and risks a torn /opt/venv.
set -euo pipefail
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="${S3_BUCKET:-pokebot-valuenet-389825051723}"
REGION="${REGION:-us-east-2}"
SRC_AMI="${SRC_AMI:-ami-0287b59d88f3fe375}"
SG="${SG:-sg-024075dbfb3236454}"
TYPE="${TYPE:-m7a.xlarge}"
NAME="tsfarm-baked-torch-$(date -u +%Y%m%d)"

if [ "${1:-}" = "--image" ]; then
  ID="$2"
  echo "creating image from $ID in $REGION ..."
  IMG=$($AWS ec2 create-image --region "$REGION" --instance-id "$ID" \
    --name "$NAME" --description "farm AMI + CPU torch preinstalled in /opt/venv" \
    --query 'ImageId' --output text)
  echo "image: $IMG  (state polls separately; terminate $ID once available)"
  echo "$IMG" > "$(dirname "$0")/.baked_ami_$REGION"
  exit 0
fi

AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)
UD="$(mktemp)"
cat > "$UD" <<EOF
#!/bin/bash
export AWS_ACCESS_KEY_ID=$AKID
export AWS_SECRET_ACCESS_KEY=$ASEC
export AWS_DEFAULT_REGION=$REGION
exec > /root/bake.log 2>&1
set -x
/opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
/opt/venv/bin/python -c "import torch; print(torch.__version__)" > /root/torch_ver.txt
aws s3 cp /root/torch_ver.txt s3://$BUCKET/truestate/rl1/bake/TORCH_OK
aws s3 cp /root/bake.log s3://$BUCKET/truestate/rl1/bake/bake.log
shutdown -h now
EOF

# ON-DEMAND deliberately: this box lives ~6 min and a reclaim mid-pip would
# leave a half-written venv that the snapshot would then bake in permanently.
ID=$($AWS ec2 run-instances --region "$REGION" --image-id "$SRC_AMI" \
  --instance-type "$TYPE" --key-name pokebot --security-group-ids "$SG" \
  --instance-initiated-shutdown-behavior stop \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=40,VolumeType=gp3}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=torch-bake}]" \
  --user-data "file://$UD" --query 'Instances[0].InstanceId' --output text)
rm -f "$UD"
echo "bake instance: $ID  ($TYPE, on-demand, $REGION)"
echo "marker       : s3://$BUCKET/truestate/rl1/bake/TORCH_OK"
echo "$ID" > "$(dirname "$0")/.bake_instance"
