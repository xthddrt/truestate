#!/bin/bash
# Harvest every farm box into training shards, then smoke-train on one box's
# shards so a broken pipeline fails LOUD before the expensive training boxes
# launch. Publishes ABLATION_HARVEST_DONE (or ABLATION_CANARY_FAILED), which is
# what launch_training.sh waits on.
#
# Split out of ablation_orchestrator.sh so harvest can be re-run on its own
# (run 1 needed exactly that: the first pass produced shards with 58% of games
# missing their winner label before harvest.py learned to recover winners from
# the per-game logs).
set -uo pipefail
AWS="/Users/sallyliu/.awscli-venv/bin/aws"
BUCKET="pokebot-valuenet-389825051723"
REGION=us-east-2
SG=sg-024075dbfb3236454
AMI=ami-0287b59d88f3fe375
S3AB="truestate/ablation1"
BOXES="${BOXES:-65}"
AKID=$($AWS configure get aws_access_key_id)
ASEC=$($AWS configure get aws_secret_access_key)

UD=$(mktemp -d)/ud-harvest.sh
cat > "$UD" <<EOF
#!/bin/bash
set -x
export AWS_ACCESS_KEY_ID=$AKID AWS_SECRET_ACCESS_KEY=$ASEC AWS_DEFAULT_REGION=$REGION
cd /opt
aws s3 cp s3://$BUCKET/$S3AB/trainer.tar.gz - | tar xz
/opt/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
# Boxes are independent, so harvest them CONCURRENTLY. Sequentially this box
# sat at 1% CPU / load 1.0 on 96 vCPU and took ~15 min per box (~16 h for 65):
# every stage is I/O- or single-thread-bound, so the only way to use the
# machine is to run many boxes at once. 16-way keeps peak RAM sane (each
# harvest holds one box's rows in memory) while saturating S3 throughput.
cat > /opt/one_box.sh <<'INNER'
#!/bin/bash
n="\$1"
mkdir -p /opt/raw/box-\$n
# rows AND logs: winner recovery reads *.p1.log.gz when the manifest was
# clobbered by a relaunch, so a rows-only sync would silently lose labels
aws s3 sync s3://BUCKET_/truestate/farm1/box-\$n/farm/ /opt/raw/box-\$n/ --quiet
/opt/venv/bin/python /opt/truestate/harvest.py /opt/raw/box-\$n /opt/shards/box-\$n \\
  > /opt/harvest-\$n.json 2>/opt/harvest-\$n.err
aws s3 sync /opt/shards/box-\$n s3://BUCKET_/S3AB_/shards/box-\$n/ --quiet
aws s3 cp /opt/harvest-\$n.json s3://BUCKET_/S3AB_/stats/box-\$n.json --quiet
rm -rf /opt/raw/box-\$n
INNER
sed -i "s|BUCKET_|$BUCKET|g; s|S3AB_|$S3AB|g" /opt/one_box.sh
chmod +x /opt/one_box.sh
seq 1 $BOXES | xargs -P 16 -n 1 /opt/one_box.sh
# smoke train on the val pool's first box (small, and never used for training)
timeout 1800 /opt/venv/bin/python /opt/truestate/train.py \
  --shards /opt/shards/box-62 --epochs 1 --batch-size 512 \
  --threads 48 --num-workers 24 --out /opt/canary > /opt/canary.log 2>&1
if grep -q "params=" /opt/canary.log; then
  aws s3 cp /opt/canary.log s3://$BUCKET/$S3AB/ABLATION_HARVEST_DONE
else
  aws s3 cp /opt/canary.log s3://$BUCKET/$S3AB/ABLATION_CANARY_FAILED
fi
shutdown -h now
EOF

for t in r7a.24xlarge r6a.24xlarge r7a.16xlarge r6a.16xlarge r5.16xlarge; do
  for a in 1 2 3; do
    ID=$($AWS ec2 run-instances --region $REGION --image-id $AMI \
      --instance-type "$t" --key-name pokebot --security-group-ids $SG \
      --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time}' \
      --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=600,VolumeType=gp3}' \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=ts-ablation-harvest}]' \
      --user-data "file://$UD" --query 'Instances[0].InstanceId' --output text 2>/dev/null)
    [ -n "$ID" ] && [ "$ID" != "None" ] && { echo "harvest box: $ID ($t)"; exit 0; }
    sleep 20
  done
done
echo "FATAL: harvest box launch failed" >&2; exit 1
