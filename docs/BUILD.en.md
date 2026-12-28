# Build Forge AI Studio 0.3.0 Reforge for Windows

[Русский](BUILD.md) · [Install and roll back](INSTALL.en.md) · [Distribution review](INSTALLER-AUDIT.md) · [Component inventory](COMPONENTS-0.3.0.csv)

## Prerequisites

Open a new PowerShell session with ordinary user permissions at the root of a separate checkout. Use Windows x64, an interactive desktop, Git, Python 3.12 x64 with venv and Node.js with npm. The reviewed build used Python 3.12.10 and Node.js 24.24.0. The installed application has its own CPython 3.12.16 runtime. A CPU is sufficient for packaging.

Start with a fresh project folder without installed dependencies or prior build artifacts. `npm ci` recreates `node_modules` and Vite replaces `frontend/dist`. Installation tests use dedicated directories under `build/reforge/packaging`. Keep `release/reforge` empty or absent. Preserve previous releases elsewhere. Keep personal models, projects and datasets outside the checkout.

The complete release check uses Git to inventory the working tree, including new files. From an extracted archive without Git, use `--unpacked` to build a private application folder or omit the mode flag to build a private installer. Repeatability covers the versions, inventory and hashes of the inputs. EXE files built on different computers may differ byte for byte.

```powershell
$pack = Join-Path (Get-Location).Path 'build\reforge\packaging'
$pool = Join-Path $pack 'pool'
$dev = Join-Path $pack 'dev-venv'
$python = Join-Path $dev 'Scripts\python.exe'
New-Item -ItemType Directory -Force -Path "$pool\wheels", "$pool\Forge-Packages", "$pool\test", "$pack\temp" | Out-Null
if (Test-Path -LiteralPath $dev) { throw 'Use a fresh build directory.' }
$env:TEMP = "$pack\temp"
$env:TMP = "$pack\temp"
$env:FORGE_AI_ROOT = "$pack\qa-root"
$env:FORGE_HOME = "$pack\qa-root\library"
$env:FORGE_CACHE = "$pack\qa-root\cache"
$env:HF_HOME = "$pack\qa-root\hf"
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
py -3.12 -I -m venv $dev
if ($LASTEXITCODE) { throw 'venv' }
```

## Pinned inputs

Keep the original archives intact. The [build input table](INSTALLER-AUDIT.md#повторяемая-сборка--repeatable-build) lists exact NSIS, CPython and FFmpeg digests. Check the applicable terms before transferring third-party archives.

| Location | Required input |
| --- | --- |
| `$pack\nsis-3.13.zip` | The official portable [NSIS 3.13](https://sourceforge.net/projects/nsis/files/NSIS%203/3.13/) ZIP |
| `$pool\python.tar.gz` | [Astral CPython](https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz), Windows x64 |
| `$pool\Forge-0.3.0-FFmpeg-source.zip` | The matching FFmpeg source and patch kit from the Reforge distribution |
| `$pool\Forge-Packages` | Six original archives from [upstream.json](../desktop/upstream.json). Each entry specifies the URL, SHA-256 and size. Decode `%2B` to `+` in file names. |
| `$pool\wheels` | [55 core wheels](../desktop/core-requirements.lock) |
| `$pool\test` | [Three test wheels](../desktop/test-requirements.lock), [pytest](https://pypi.org/project/pytest/9.2.0/), [pluggy](https://pypi.org/project/pluggy/1.7.0/), [iniconfig](https://pypi.org/project/iniconfig/2.3.1/) |

Skip the following downloads when the wheel cache is ready. Both commands contact PyPI, reject source builds and require matching SHA-256 digests.

```powershell
& $python -m pip --isolated --disable-pip-version-check download --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r desktop/core-requirements.lock --dest "$pool\wheels"
if ($LASTEXITCODE) { throw 'core wheels' }
& $python -m pip --isolated --disable-pip-version-check download --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r desktop/test-requirements.lock --dest "$pool\test"
if ($LASTEXITCODE) { throw 'test wheels' }
```

## Build the interface and test environment

Review package origins and license terms first. The [CPU lock](../desktop/cpu-requirements.lock) includes all 60 CPU wheels, including the five from `Forge-Packages`. The test environment is installed offline. The root `requirements.lock` describes a separate CUDA development environment.

`npm ci` contacts the npm registry for missing packages. For an offline build, prepare a verified `$pack\npm` cache and add `--offline` to both `ci` commands. Dependency lifecycle scripts are disabled. The project's own `build` script compiles both languages and generates license notices.

```powershell
& $python -B desktop/components.py $pool --check
if ($LASTEXITCODE) { throw 'component inventory' }
& $python -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-index --no-deps --only-binary=:all: --require-hashes --find-links "$pool\wheels" --find-links "$pool\Forge-Packages" --find-links "$pool\test" -r desktop/cpu-requirements.lock -r desktop/test-requirements.lock
if ($LASTEXITCODE) { throw 'CPU test environment' }
npm.cmd --prefix frontend --cache "$pack\npm" --ignore-scripts --no-audit --fund=false ci
if ($LASTEXITCODE) { throw 'frontend npm ci' }
npm.cmd --prefix desktop --cache "$pack\npm" --ignore-scripts --no-audit --fund=false ci
if ($LASTEXITCODE) { throw 'desktop npm ci' }
node .\frontend\scripts\check-i18n.mjs
if ($LASTEXITCODE) { throw 'translations' }
npm.cmd --prefix frontend --cache "$pack\npm" --ignore-scripts run build
if ($LASTEXITCODE) { throw 'frontend build' }
```

## Preflight checks

For a local dependency review, save the public [npm](https://storage.googleapis.com/osv-vulnerabilities/npm/all.zip) and [PyPI](https://storage.googleapis.com/osv-vulnerabilities/PyPI/all.zip) snapshots as `npm.zip` and `PyPI.zip` under `$pack`. Exit code 1 requires manual review. The reviewed snapshots produced one Pillow match. Assess new matches and native libraries separately. See the [audit and residual risks](INSTALLER-AUDIT.md).

```powershell
& $python -B desktop/audit.py $pack
```

After reviewing the results, run these checks. This selection excludes live Wasmtime execution. The local secret scanner reports categories and relative locations only. It also checks `docs/screenshots`, the tutorial thumbnails, `.gitignore` coverage and the presence of GitHub Actions workflows.

```powershell
& $python -B -m pytest -p no:cacheprovider -q tests/test_public_beta.py tests/test_installer_reforge.py tests/test_installer_review.py tests/test_installer_runners.py tests/test_installer_runtime.py tests/test_installer_wasi.py tests/test_data_sandbox.py tests/test_ml_beta.py::test_gguf_uses_pinned_module_for_embedded_python -k 'not real_wasi'
if ($LASTEXITCODE) { throw 'tests' }
& $python -B desktop/review_sources.py --write-list
if ($LASTEXITCODE) { throw 'source review' }
```

## Installer and test installation

Finish all application, UI and dependency changes first. Rebuild the UI after its last change. The `--qa` mode enables the main-process inspector for private Playwright diagnostics. The `--release` mode disables this inspector and produces an **unsigned** Windows installer. No signing certificate is used.

The builder checks cancellation, missing and corrupt archives, offline installation, file digests, occupied destinations and preservation of test files on removal. Setup requires no registry writes, login items, shortcuts or administrative privileges. When prompted, enter the path of the new `build-…` folder printed after `Building in`.

```powershell
& $python -B -u desktop/stage.py $pool --release
if ($LASTEXITCODE) { throw 'packaging' }
$work = Read-Host 'Path to the new build-* directory'
& $python -B -u desktop/verify_setup.py $work $pool --keep
if ($LASTEXITCODE) { throw 'offline installation' }
& $python -B -u desktop/runtime_probe.py $work --installed
if ($LASTEXITCODE) { throw 'CPU runtime' }
& $python -B -u desktop/window_probe.py $work --installed --languages --early
if ($LASTEXITCODE) { throw 'window check' }
```

The installed test copy is `build/reforge/packaging/local/Forge AI Studio.exe`. Before `--keep`, the parent directory must have no existing `local`, `Forge-Packages` or installer copy. Run the CPU checks and window checks sequentially. The latter use temporary Russian and English profiles and cover early exit and restart. Inspect the captured application windows in the new `window-…` folder. Include only reviewed examples without personal information under `docs/screenshots`.

## Sources and SHA-256

Complete the reports before the following commands. The private `delivery.json` associates tested artifacts with the application source hashes. Changes to `desktop`, `forge`, `frontend`, `examples`, `requirements.lock` or the component inventory require a fresh build. Reports and screenshots can be updated until the source ZIP is created.

```powershell
& $python -B -u desktop/review_sources.py --assemble $work --write-list
if ($LASTEXITCODE) { throw 'source archive and checksums' }
& $python -B -u desktop/review_sources.py --release
if ($LASTEXITCODE) { throw 'release review' }
Get-ChildItem -LiteralPath '.\release\reforge' -File | Get-FileHash -Algorithm SHA256
```

The `--assemble` command expects four staged files. It adds the reviewed source ZIP, INSTALL.md and SHA256SUMS. The `--release` command verifies all six digests and each member of the ZIP. See the [complete list](INSTALL.en.md). Build directories, caches and trained weights stay private. These commands do not publish or push files.
