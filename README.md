# RED AI CORE

Private central repository for the RED AI project.

## Development order
1. Build and verify RED AI Core in Kaggle.
2. Add supporting modules only after Core is stable.
3. Connect future notebooks and services through defined interfaces.
4. Maintain project-file backups every five minutes where the runtime is active.

## Safety and preservation
- Do not modify the attached Hunyuan3D dataset in `/kaggle/input/`.
- Do not load large model weights during Core initialization.
- Keep secrets and API tokens out of Git history.
- Treat Kaggle notebook versions and project-file backups as separate recovery mechanisms.

## Current status
Repository initialized. Core implementation and Kaggle execution bridge are not yet verified.
