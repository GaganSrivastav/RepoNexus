#!/usr/bin/env bash
set -euo pipefail

BACKUP_DIR="/var/backups/reponexus"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_FILE="${BACKUP_DIR}/reponexus_${TIMESTAMP}.sql.gz"

mkdir -p "${BACKUP_DIR}"
chmod 700 "${BACKUP_DIR}"

sudo -u postgres pg_dump --clean --if-exists --no-owner --no-privileges reponexus | gzip > "${BACKUP_FILE}"
chmod 600 "${BACKUP_FILE}"

# Keep the 7 most recent daily backups to conserve Always Free boot volume space.
find "${BACKUP_DIR}" -name "reponexus_*.sql.gz" -type f -mtime +7 -delete

echo "Backup saved: ${BACKUP_FILE}"
