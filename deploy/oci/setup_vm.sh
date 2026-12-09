#!/usr/bin/env bash
set -euo pipefail

# RepoNexus — Ubuntu 24.04 ARM64 Setup Script for OCI Always Free (VM.Standard.A1.Flex)
# Run on the OCI VM as ubuntu (with sudo privileges):
#   REPO_URL="https://github.com/<user>/RepoNexus.git" bash setup_vm.sh

REPO_URL="${REPO_URL:-}"
APP_DIR="/opt/reponexus"
DB_NAME="reponexus"
DB_USER="reponexus_user"

if [[ -z "${REPO_URL}" ]]; then
  echo "ERROR: Set REPO_URL=https://github.com/<user>/RepoNexus.git before running."
  exit 1
fi

echo "[1/7] Installing system packages..."
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git nginx ufw curl ca-certificates gnupg lsb-release openssl

echo "[2/7] Installing PostgreSQL 17 and pgvector from PGDG..."
sudo install -d /usr/share/postgresql-common/pgdg
sudo curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc
echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" | sudo tee /etc/apt/sources.list.d/pgdg.list > /dev/null
sudo apt-get update
sudo apt-get install -y postgresql-17 postgresql-17-pgvector
sudo systemctl enable --now postgresql

echo "[3/7] Configuring local-only PostgreSQL database and pgvector..."
if [[ ! -f "${APP_DIR}/.db_initialized" ]]; then
  DB_PASS="$(openssl rand -hex 20)"
  sudo -u postgres psql -v ON_ERROR_STOP=1 <<SQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '${DB_USER}') THEN
    CREATE ROLE ${DB_USER} WITH LOGIN PASSWORD '${DB_PASS}';
  END IF;
END
\$\$;
SELECT 'CREATE DATABASE ${DB_NAME} OWNER ${DB_USER}'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '${DB_NAME}')\gexec
SQL
  sudo -u postgres psql -d "${DB_NAME}" -v ON_ERROR_STOP=1 -c "CREATE EXTENSION IF NOT EXISTS vector;"
  sudo -u postgres psql -d "${DB_NAME}" -v ON_ERROR_STOP=1 -c "GRANT ALL PRIVILEGES ON DATABASE ${DB_NAME} TO ${DB_USER};"
else
  DB_PASS="EXISTING_PASSWORD_IN_ENV"
fi

echo "[4/7] Cloning/updating RepoNexus into ${APP_DIR}..."
if [[ ! -d "${APP_DIR}/.git" ]]; then
  sudo mkdir -p "${APP_DIR}"
  sudo chown -R "$USER:$USER" "${APP_DIR}"
  git clone "${REPO_URL}" "${APP_DIR}"
else
  git -C "${APP_DIR}" pull --ff-only
fi

echo "[5/7] Creating Python virtual environment and installing ARM64 dependencies..."
python3 -m venv "${APP_DIR}/venv"
"${APP_DIR}/venv/bin/pip" install --upgrade pip
"${APP_DIR}/venv/bin/pip" install -r "${APP_DIR}/requirements.txt"

mkdir -p "${APP_DIR}/.cache/huggingface" "${APP_DIR}/.cache/torch"

if [[ ! -f "${APP_DIR}/.env" ]]; then
  cat > "${APP_DIR}/.env" <<ENV
DATABASE_URL=postgresql://${DB_USER}:${DB_PASS}@127.0.0.1:5432/${DB_NAME}
OPENAI_API_KEY=${OPENAI_API_KEY:-REPLACE_WITH_YOUR_GEMINI_API_KEY}
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=gemini-3.5-flash
GITHUB_TOKEN=${GITHUB_TOKEN:-}
HF_HOME=${APP_DIR}/.cache/huggingface
SENTENCE_TRANSFORMERS_HOME=${APP_DIR}/.cache/huggingface
TORCH_HOME=${APP_DIR}/.cache/torch
REPONEXUS_EMBEDDING_MODEL=all-MiniLM-L6-v2
REPONEXUS_MAX_FILES=50
REPONEXUS_MAX_FILE_BYTES=153600
REPONEXUS_CHUNK_LINES=60
REPONEXUS_CHUNK_OVERLAP=12
REPONEXUS_RAG_TOP_K=6
FLASK_ENV=production
FLASK_DEBUG=0
CORS_ORIGINS=*
ENV
  chmod 600 "${APP_DIR}/.env"
  touch "${APP_DIR}/.db_initialized"
  echo "Created ${APP_DIR}/.env — verify OPENAI_API_KEY before running RAG chat."
fi

echo "[6/7] Configuring systemd, Nginx, and daily DB backups..."
sudo cp "${APP_DIR}/deploy/oci/reponexus.service" /etc/systemd/system/reponexus.service
sudo systemctl daemon-reload
sudo systemctl enable --now reponexus

sudo cp "${APP_DIR}/deploy/oci/nginx-reponexus.conf" /etc/nginx/sites-available/reponexus
sudo ln -sf /etc/nginx/sites-available/reponexus /etc/nginx/sites-enabled/reponexus
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl enable --now nginx

sudo install -m 750 "${APP_DIR}/deploy/oci/backup_db.sh" /usr/local/bin/reponexus-backup-db
echo "0 3 * * * root /usr/local/bin/reponexus-backup-db >/var/log/reponexus-backup.log 2>&1" | sudo tee /etc/cron.d/reponexus-backup > /dev/null

echo "[7/7] Configuring UFW firewall (22, 80, 443 only; PostgreSQL 5432 private)..."
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw --force enable

echo "Setup complete! Check status with: sudo systemctl status reponexus nginx postgresql"
