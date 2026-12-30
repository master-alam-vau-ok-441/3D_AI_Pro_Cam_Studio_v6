# 3D AI Pro Cam Studio v6

Organized Windows desktop studio package (PySide6 + OpenCV + NumPy).

## Folder Structure
- `app.py` — Main studio UI & live pipeline
- `modules/` — `ai_engine.py`, `effects.py`, `liveness.py`, `style.py`, `vcam.py`
- `config/studio_config.json` — Layout & 6-slot configuration
- `assets/` — Placeholder/sample assets folder
- `scripts/build_exe.bat` — Local Windows PyInstaller build helper
- `.github/workflows/build-windows-exe.yml` — GitHub Actions `.exe` build workflow
