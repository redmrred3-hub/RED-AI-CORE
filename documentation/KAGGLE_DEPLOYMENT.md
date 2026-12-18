# Kaggle Deployment & Temporary Storage Guide

## 1. Security for Private Repositories

Never store a GitHub Personal Access Token inside notebook cells or commit it to Git.
Use **Kaggle Secrets** (`GITHUB_TOKEN`) as demonstrated in `scripts/RED_AI_Kaggle_Runner.ipynb`.

## 2. Preserving Kaggle Temporary Working Storage

`/kaggle/working/` has an approximate **20 GB** budget and is **ephemeral** if a Kaggle session expires without saving a version or exporting backups.

RED AI Stage 12 (`storage/recovery_manager.py`) provides:
- Atomic checkpoints in `storage/checkpoints/`.
- Disk budget warnings when `/kaggle/working/RED_AI_CORE` exceeds 80% of the 20 GB budget.
- Explicit SHA256-verified ZIP backups (`backups/red_ai_backup_<timestamp>.zip`) triggered from the Browser Studio (`Backup Session`), `POST /api/storage/backup`, or `core.storage.create_backup_archive()`.
- Download your backup ZIP or exported `.glb`/`.obj` files from the browser before closing the Kaggle session.
