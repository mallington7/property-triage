#!/bin/bash
# Manual VM route: install/refresh the app on one EC2 instance (Amazon Linux 2023, ARM or x86).
# Copy app.zip, vm.env and this script to the VM (same folder), then:   sudo bash vm-setup.sh
# Re-run after copying a new app.zip to redeploy. The database lives in the Docker volume triage-data.
set -euo pipefail
cd "$(dirname "$0")"

APP_DIR=/opt/triage
[ -f app.zip ] || { echo "app.zip not found next to this script"; exit 1; }
mkdir -p "$APP_DIR"
if [ -f vm.env ]; then
  tr -d '\r' < vm.env > "$APP_DIR/env" && chmod 600 "$APP_DIR/env" && rm -f vm.env   # newest settings win
fi
[ -f "$APP_DIR/env" ] || { echo "vm.env not found (copy infra/vm.env.example, fill it in)"; exit 1; }
set -a; . "$APP_DIR/env"; set +a

if ! command -v docker >/dev/null; then
  dnf install -y docker
  systemctl enable --now docker
fi
# Small instances (1 GB RAM) need swap for the image build.
if ! swapon --show | grep -q /swapfile; then
  dd if=/dev/zero of=/swapfile bs=1M count=1024 status=none && chmod 600 /swapfile
  mkswap /swapfile >/dev/null && swapon /swapfile && echo "/swapfile swap swap defaults 0 0" >> /etc/fstab
fi

rm -rf "$APP_DIR/src" && mkdir -p "$APP_DIR/src"
python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" app.zip "$APP_DIR/src"
docker build -q -t property-triage:latest "$APP_DIR/src"

if [ -n "${S3_BUCKET:-}" ]; then
  # Seed documents (PDF/DOCX/MD) live in S3; a fresh database ingests them at start-up (bundled copies are the fallback).
  if [ -n "${KB_S3_PREFIX:-}" ]; then
    aws s3 sync "$APP_DIR/src/knowledge/seed" "s3://$S3_BUCKET/$KB_S3_PREFIX" --delete --only-show-errors \
      --region "${AWS_REGION:-us-east-1}"
    echo "knowledge seed documents synced to s3://$S3_BUCKET/$KB_S3_PREFIX"
  fi
  # Daily consistent SQLite backup to S3 (systemd timer).
  cat > "$APP_DIR/backup.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
set -a; . /opt/triage/env; set +a
docker exec triage python -c "import sqlite3; s=sqlite3.connect('/data/triage.db'); d=sqlite3.connect('/data/backup.db'); s.backup(d); d.close()"
docker cp triage:/data/backup.db /opt/triage/backup.db
aws s3 cp /opt/triage/backup.db "s3://$S3_BUCKET/backups/triage-$(date +%F).db" --only-show-errors --region "${AWS_REGION:-us-east-1}"
rm -f /opt/triage/backup.db
echo "backup uploaded: s3://$S3_BUCKET/backups/triage-$(date +%F).db"
EOF
  chmod 700 "$APP_DIR/backup.sh"
  printf '[Unit]\nDescription=Back up the Property Triage database to S3\n[Service]\nType=oneshot\nExecStart=%s/backup.sh\n' \
    "$APP_DIR" > /etc/systemd/system/triage-backup.service
  printf '[Unit]\nDescription=Daily Property Triage database backup\n[Timer]\nOnCalendar=daily\nPersistent=true\n[Install]\nWantedBy=timers.target\n' \
    > /etc/systemd/system/triage-backup.timer
  systemctl daemon-reload && systemctl enable --now triage-backup.timer >/dev/null
fi

# Container logs go to CloudWatch when LOG_GROUP is set (the instance role needs logs:CreateLogStream/PutLogEvents).
LOG_OPTS=()
if [ -n "${LOG_GROUP:-}" ]; then
  LOG_OPTS=(--log-driver awslogs --log-opt awslogs-region="${AWS_REGION:-us-east-1}"
            --log-opt awslogs-group="$LOG_GROUP" --log-opt awslogs-stream=app)
fi
docker rm -f triage >/dev/null 2>&1 || true
docker run -d --name triage --restart unless-stopped -p 80:8000 -v triage-data:/data \
  "${LOG_OPTS[@]}" --env-file "$APP_DIR/env" property-triage:latest
docker image prune -f >/dev/null

for i in $(seq 1 30); do
  if curl -fs http://127.0.0.1/health >/dev/null; then echo "deployed and healthy: $(curl -s http://127.0.0.1/health)"; exit 0; fi
  sleep 2
done
echo "container did not become healthy:"; docker logs --tail 50 triage; exit 1
