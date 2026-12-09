# RepoNexus Deployment Guide (OCI Always Free & Render)

## Option 1: Oracle Cloud Infrastructure (OCI) Always Free (`₹0/month`) — Recommended

An OCI Always Free `VM.Standard.A1.Flex` (Ampere ARM64) instance comfortably runs the complete RepoNexus stack (Flask + Gunicorn + Nginx + PostgreSQL + `pgvector` + PyTorch + `all-MiniLM-L6-v2` + Gemini RAG) on a single VM with zero monthly cost.

### 1. Always Free Resource Checklist (Verify in OCI Console)

Before clicking **Create**, verify every item shows the **Always Free-eligible** badge:
- **Compute Shape**: `VM.Standard.A1.Flex` (Ampere ARM64)
  - **OCPUs**: `2` (or `1`) — Always Free quota is up to 2 OCPUs / 12 GB RAM total
  - **Memory**: `12 GB` (or `6 GB`) — easily holds the ~625 MB `all-MiniLM-L6-v2` + PyTorch footprint
- **Image**: `Canonical Ubuntu 24.04` (`aarch64` / ARM64)
- **Boot Volume**: `50 GB` (within the 200 GB Always Free block storage pool)
- **Networking**: 1 VCN + public subnet + ephemeral public IPv4 (Always Free; allow ingress TCP `22`, `80`, `443` in the VCN Security List; keep `5432` closed)

### 2. Provision & Bootstrap the VM

1. Create the VM in OCI Console, download the generated SSH private key (`ssh-key-*.key`), and note the VM's **Public IPv4 Address**.
2. In OCI Console → **Virtual Cloud Networks** → your subnet's **Security List**, add **Ingress Rules** for `0.0.0.0/0` TCP ports `80` and `443` (port `22` is enabled by default).
3. SSH into the VM and run `deploy/oci/setup_vm.sh`:
   ```bash
   ssh -i /path/to/ssh-key.key ubuntu@<VM_PUBLIC_IP>
   curl -fsSL https://raw.githubusercontent.com/<YOUR_USER>/<YOUR_REPO>/main/deploy/oci/setup_vm.sh -o setup_vm.sh
   REPO_URL="https://github.com/<YOUR_USER>/<YOUR_REPO>.git" bash setup_vm.sh
   ```
4. Edit `/opt/reponexus/.env` on the VM to set your real `OPENAI_API_KEY` (and optional `GITHUB_TOKEN`), then restart Gunicorn:
   ```bash
   sudo nano /opt/reponexus/.env
   sudo systemctl restart reponexus
   ```
5. *(Optional free HTTPS)* Point a free `<VM_PUBLIC_IP>.sslip.io` hostname (or your own domain) in `/etc/nginx/sites-available/reponexus` (`server_name <VM_PUBLIC_IP>.sslip.io;`) and run `sudo apt install -y certbot python3-certbot-nginx && sudo certbot --nginx`.

### 3. Migrate Existing Local PostgreSQL Data (Optional)

A verified local backup exists at `E:\RepoNexusCache\backups\reponexus_local_backup.sql`.
To copy and restore it onto the OCI VM without touching your local database:

```powershell
scp -i C:\path\to\ssh-key.key E:\RepoNexusCache\backups\reponexus_local_backup.sql ubuntu@<VM_PUBLIC_IP>:/tmp/
```
Then on the OCI VM:
```bash
sudo -u postgres psql -d reponexus -f /tmp/reponexus_local_backup.sql
rm -f /tmp/reponexus_local_backup.sql
sudo -u postgres psql -d reponexus -c "SELECT repo_slug, COUNT(*) FROM reponexus_code_chunks GROUP BY repo_slug;"
```

### 4. Operations & Maintenance Commands (OCI VM)

- **Restart application**: `sudo systemctl restart reponexus`
- **Restart PostgreSQL**: `sudo systemctl restart postgresql`
- **Inspect application logs**: `sudo journalctl -u reponexus -n 100 --no-pager`
- **Inspect Nginx logs**: `sudo tail -n 100 /var/log/nginx/error.log`
- **Create manual DB backup**: `sudo /usr/local/bin/reponexus-backup-db` (stored in `/var/backups/reponexus/`)
- **Restore DB backup**: `gunzip -c /var/backups/reponexus/reponexus_YYYYMMDD_HHMMSS.sql.gz | sudo -u postgres psql -d reponexus`
- **Update after `git push`**:
  ```bash
  cd /opt/reponexus && git pull --ff-only && ./venv/bin/pip install -r requirements.txt && sudo systemctl restart reponexus
  ```

---

## Option 2: Render Blueprint Reference (`render.yaml`)

`render.yaml` is also preserved in the repository, though note our empirical RAM measurement (`~625.4 MB` once `all-MiniLM-L6-v2` + PyTorch loads) exceeds Render's 512 MB Free Web Service limit and would require Render Standard (`2 GB` RAM, `$25/mo`) unless embeddings are moved to an external API or ONNX. OCI Always Free (`12 GB` RAM) runs the full stack at **₹0/month**.
