# DepthMap AI Generator

DepthMap AI Generator is a local desktop batch tool for creating **depth maps**,
**surface normal maps**, and WebP files from images and folders — with both a
1-click desktop UI and a local headless Agent API, without running ComfyUI.

This application was created as a base tool for adding depth to 2D images and
for preparing source maps used by game effects, parallax views, and other 2.5D
experiments. Tools such as ImageToASCII3D, and future 2.5D image effects, can
use these depth maps as an input source.

[![DepthMap AI Generator showing a completed depth-map batch](assets/depth-map-ai-generator.png)](assets/depth-map-ai-generator.png)

_Click the screenshot to view it at full size._

## Example assets

The repository includes the source image and generated depth-map examples used
in the screenshot. Click any image to view the original asset.

| Source image | Depth Anything output | MDA output |
| --- | --- | --- |
| [![Meat Festival source image](assets/meatFestival.jpg)](assets/meatFestival.jpg) | [![Depth Anything depth map](assets/meatFestival_depth.png)](assets/meatFestival_depth.png) | [![MDA depth map](assets/meatFestival_depth_MDA.png)](assets/meatFestival_depth_MDA.png) |

## Features

- Drag in one image, many images, or folders.
- Recursively scan image folders.
- Generate depth maps beside source images.
- Optional output folder override, with same-folder output as the default.
- Cancel active model downloads or batch jobs.
- Optional resize-before-depth mode with aspect ratio preserved.
- Depth outputs: 8-bit PNG, 16-bit PNG, or raw `.npy`.
- Co-resident surface normal maps (`generateNormal: true`): `prs-eth/marigold-normals-v1-1` (`2.58 GB` fp16, `1024px`, 4 DDIM steps) stays loaded in GPU VRAM alongside `DA3MONO-LARGE` so depth and normal maps can be generated in a single pass.
- Optional source-image WebP conversion, off by default.
- PNG alpha is preserved with lossless WebP.
- JPG-style inputs use configurable WebP quality.
- Existing outputs get numbered filenames such as `_depth_2.png` when overwrite
  is off.
- The queue keeps output history per source image and shows recent output
  thumbnails first, so tuning changes can be compared without leaving the app.
- Model selector:
  - `depth-anything/DA3MONO-LARGE` by default (`1.34 GB`, `1008px` default `processRes`, 8 GB+ VRAM) — best single-image depth sharpness, clean 3D prop relief, and ~3× faster than MDA at `1008px`.
  - `sy000/MDA/mda_mog_sky_l2` (`5.42 GB`, recommended for 12 GB+ VRAM) — DA3-Giant fine-tune with sky masking.
  - `depth-anything/DA3-LARGE-1.1` (`1.64 GB`, 8 GB+ VRAM) as a multi-view DA3 fallback.
  - `depth-anything/DA3-SMALL` (`137 MB`) for lower VRAM machines around 4 GB+ VRAM.
- First-launch model picker with Later option.
- Model download progress with percent and downloaded size.
- Optional Keep model loaded mode, enabled by default, to keep the selected model warm between
  jobs.
- Startup model preload when the selected model is already installed.
- Buttons to open the model install folder and package report.
- Device selector: Auto, CUDA, Apple MPS, CPU.
- NVIDIA VRAM usage display when `nvidia-smi` is available.
- Orange/black scalable 16:9 UI.

## Linux / Omarchy

Each GitHub release includes a Linux AppImage (`DepthMap.AI.Generator_<version>_amd64.AppImage`) next to the Windows builds. Make it executable (`chmod +x`) and run it, or let [Neko Legends Control Center](https://github.com/neko-legends/neko-legends-control-center) install, update and launch it for you. Tested on Omarchy (Arch Linux + Hyprland, Wayland, NVIDIA). The Python runtime is set up with [`uv`](https://docs.astral.sh/uv/), which Omarchy already includes; models and environments go in `~/NekoLegendsAI` by default; set `NEKO_AI_HOME` to use another location.

## Agent API

The local Agent API is on by default so AI agents and the Neko Legends Control
Center can use the app immediately. Disable it from Settings with the `Agent API`
toggle if desired. The default port is `17334`, and the Settings panel lets you
change it before or after enabling the API. When enabled, DepthMap AI Generator
listens only on `127.0.0.1` and shows the active URL beside the toggle.

Useful endpoints:

- `GET /health`
- `GET /openapi.json`
- `GET /status` (includes `lastJob`, the most recent job's result)
- `GET /jobs` and `GET /jobs/{jobId}`: job status (`running`, `completed`,
  `completed_with_errors`, `failed`, `canceled`), outputs and error messages
- `GET /runtime`
- `GET /vram`
- `GET /models`
- `POST /download-model`
- `POST /preload`
- `POST /generate`
- `POST /cancel`
- `POST /stop-worker`

`POST /generate` returns a `jobId`; poll `GET /jobs/{jobId}` until `status` is
no longer `running`. Worker failures (bad input, GPU errors, a crashed worker)
are reported there as `failed` with an `error` message.

Headless mode: run the app with `--headless --agent-api-port <port>` (or set
`DEPTHMAP_AGENT_API_PORT` / `NEKO_AGENT_API_PORT`). An explicit port always
wins over the port saved in Settings and in the shared
`agent-api-registry.json`.

Example generation request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:17334/generate -ContentType 'application/json' -Body (@{
  paths = @("D:\images\source.png")
  options = @{
    modelRepo = "sy000/MDA/mda_mog_sky_l2"
    outputFormat = "png8"
    generateDepth = $true
    convertWebp = $false
  }
} | ConvertTo-Json -Depth 5)
```

## Development

Prerequisites:

- Node.js 20.19+ or 22.12+
- Rust toolchain for Tauri builds
- Python 3.10, 3.11, or 3.12
- Git

## AI Agent Installation

Use these steps when installing or validating the app from an automated coding
agent.

1. Clone the repository.

```powershell
git clone https://github.com/neko-legends/depth-map-generator.git
cd depth-map-generator
```

2. Confirm required tools are available.

```powershell
node --version
npm --version
python --version
cargo --version
rustc --version
```

3. Install JavaScript dependencies from the committed lockfile.

```powershell
npm ci
```

4. Run source and package checks.

```powershell
npm audit
npm run build
python -m py_compile python\da3_worker.py
```

5. Start the desktop app in development mode.

```powershell
npm run tauri:dev
```

6. Build release artifacts.

```powershell
npm run release:build
```

Expected Windows outputs:

- `release\portable\depth-map-ai-generator.exe`
- `release\installer\DepthMap AI Generator_26.12.14_x64-setup.exe`

`src-tauri\target\release` is Tauri's raw build output. `release\portable` and
`release\installer` are the published artifact folders that should be used for
sharing builds.

Runtime notes for agents:

- Do not commit `node_modules`, `dist`, `dist-portable`, `src-tauri/target`, model
  folders, app-data Python environments, generated depth maps, or installer
  files.
- The app downloads model weights at runtime. Do not add Hugging Face model
  files to the repository.
- Direct Python runtime dependencies are pinned in `python/runtime-lock.txt`
  and mirrored by `python/da3_worker.py`.
- WebP-only runs install Pillow in the app-managed Python environment.
- Depth runs install the ML stack, Depth Anything 3, and the selected model.
  MDA also installs its runtime helpers, downloads the upstream MDA source, and
  downloads the `sy000/MDA` checkpoint.
- When `nvidia-smi` is available, the app-managed environment installs PyTorch
  from the CUDA 12.8 wheel index and pins NumPy below 2 for Depth Anything
  compatibility.
- Python 3.13+ is not selected for the app-managed environment because some ML
  dependencies may not publish compatible wheels yet.
- NVIDIA VRAM display depends on `nvidia-smi`; it is allowed to show unavailable
  on machines without NVIDIA drivers.
- Use `npm ci` for reproducible installs. Do not use `npm install` unless the
  task is specifically to update JavaScript packages and commit the resulting
  `package-lock.json` change.

Install JavaScript dependencies from the lockfile:

```powershell
npm ci
```

Run the frontend only:

```powershell
npm run dev
```

Run the desktop app:

```powershell
npm run tauri:dev
```

Build the NSIS setup installer and portable release executable:

```powershell
npm run release:build
```

## JavaScript Dependency Locking

The repository commits `package-lock.json` and pins direct JavaScript package
versions in `package.json`. This is intentional. Fresh installs should use
`npm ci`, which installs the exact package versions and integrity hashes from
the lockfile instead of resolving new package versions from npm.

This reduces supply-chain risk for distributed builds. npm packages can be
compromised after a project is working, including through maintainer account
compromise or malicious transitive releases. Locked installs do not make npm
perfectly safe, but they prevent accidental silent upgrades during normal
development and CI.

Direct runtime dependencies:

- `@tauri-apps/api` `2.11.0`: frontend API bridge into the Tauri shell.
- `@tauri-apps/plugin-dialog` `2.7.1`: native image/folder picker support.
- `@tauri-apps/plugin-opener` `2.5.4`: opens model/package folders and reports.
- `lucide-react` `0.468.0`: UI icons.
- `react` `18.3.1`: app UI framework.
- `react-dom` `18.3.1`: React DOM renderer.

Direct development dependencies:

- `@tauri-apps/cli` `2.11.2`: Tauri dev/build command.
- `@types/react` `18.3.28`: React TypeScript types.
- `@types/react-dom` `18.3.7`: React DOM TypeScript types.
- `@vitejs/plugin-react` `5.1.2`: React support for Vite.
- `typescript` `5.9.3`: TypeScript compiler.
- `vite` `7.3.3`: frontend dev server and production bundler.

When intentionally upgrading packages:

1. Update exact versions in `package.json`.
2. Run `npm install` to refresh `package-lock.json`.
3. Run `npm audit`.
4. Run `npm run build`.
5. Run `npm run release:build`.
6. Review and commit both `package.json` and `package-lock.json`.

The current locked JavaScript tree has been checked with `npm audit` and reports
zero known npm advisory vulnerabilities at the time of this update. A targeted
check for package names involved in recent npm supply-chain incidents found only
`debug@4.4.3` as a transitive development dependency of Babel through
`@vitejs/plugin-react`; the known compromised `debug@4.4.2` version is not in
the lockfile.

## Python Runtime Locking

The app creates its own Python environment at runtime instead of committing a
project `.venv`. Direct runtime packages are pinned in
`python/runtime-lock.txt` and mirrored in `python/da3_worker.py`. This is
intentional: unpinned Python installs can silently switch PyTorch wheel flavors,
pull NumPy versions incompatible with Depth Anything, or change MDA transitive
behavior.

Pinned runtime choices include:

- PyTorch `2.11.0` / torchvision `0.26.0`.
- CUDA builds from the PyTorch CUDA 12.8 wheel index when `nvidia-smi` is
  available.
- NumPy `1.26.4` for Depth Anything compatibility.
- Depth Anything 3 pinned to commit
  `41736238f5bced4debf3f2a12375d2466874866d`.
- MDA source pinned to commit
  `0a4ae22e6994a9794dfb24a1275c7fbf59112f2a`.

When intentionally upgrading Python runtime packages:

1. Update `python/runtime-lock.txt`.
2. Update matching constants in `python/da3_worker.py`.
3. Bump the relevant app-managed environment marker in `python/da3_worker.py`.
4. Run `python -m py_compile python\da3_worker.py`.
5. Run a CUDA availability check in the app-managed environment when NVIDIA
   support matters.
6. Run an MDA preload and one small MDA batch job.
7. Run `npm run release:build`.

## Model And License Notes

The application code is MIT licensed. Downloaded MDA and Depth Anything models,
checkpoints, and source projects remain governed by their own licenses and
attribution requirements.

Model pages:

- https://huggingface.co/sy000/MDA
- https://huggingface.co/depth-anything/DA3-LARGE-1.1
- https://huggingface.co/depth-anything/DA3-SMALL

MDA:

- https://github.com/biansy000/MDA

Depth Anything 3:

- https://github.com/ByteDance-Seed/depth-anything-3
