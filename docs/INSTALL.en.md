# Installing Forge AI Studio 0.3.0 Reforge for Windows

[Русский](INSTALL.md) · [Migration](MIGRATION.en.md) · [Local models and GGUF](INSTALLER.en.md) · [Build](BUILD.en.md) · [Component inventory](COMPONENTS-0.3.0.csv) · [Distribution review](INSTALLER-AUDIT.md)

[Download Windows x64](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-AI-Studio-0.3.0-windows-x64.exe) · [SHA256SUMS](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/SHA256SUMS) · [GPU setup](GPU.en.md) · [FAQ](FAQ.en.md)

Installer size 71,480,955 bytes. SHA-256 `cbce8db975df86ca0db09da5faff1ceb32e60a77eec5d1f4c229b85f8fe99ae2`.

## Before you start

Use a standard Windows x64 account. Testing used Windows 11. The [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170) is required. Setup stops if it is missing. Forge does not modify system runtimes or drivers. A separate Python or Node.js installation is unnecessary.

| Selection | Setup downloads | Free space on destination drive |
| --- | --- | --- |
| Standard CPU installation | 6 archives, 342,223,806 bytes | 3 GiB |
| Optional NVIDIA CUDA 13.2 | 15 more archives, 2,257,159,962 bytes | Another 10 GiB |

Allow additional space for temporary extraction, photos, models, projects and caches. The standard installation supports the first lesson. Setup does not download large models.

## Release files and integrity

**The installer and application executable are unsigned.** Windows might display an unknown publisher warning. Keep SmartScreen, antivirus and other protections enabled. Stop if you cannot verify the origin of the files. A matching digest confirms the file contents. The authenticity of the checksum list requires separate verification.

| File | Purpose |
| --- | --- |
| `Forge-AI-Studio-0.3.0-windows-x64.exe` | Windows x64 setup for a standard user |
| `Forge-AI-Studio-0.3.0-Reforge-Source.zip` | Forge source code, documentation and examples |
| `Forge-0.3.0-FFmpeg-source.zip` | Corresponding FFmpeg source and changes for this Electron release |
| `upstream.json` and `cuda.json` | Original archive URLs, SHA-256 digests and byte counts |
| `INSTALL.md` | Short English and Russian setup guide |
| `SHA256SUMS` | Checksums for these six files |

Confirm `SHA256SUMS` against a trusted source. Open PowerShell in the folder containing the complete kit. The following check reads only the listed files.

```powershell
$files = @(
    'Forge-AI-Studio-0.3.0-windows-x64.exe',
    'Forge-AI-Studio-0.3.0-Reforge-Source.zip',
    'Forge-0.3.0-FFmpeg-source.zip',
    'upstream.json',
    'cuda.json',
    'INSTALL.md'
)
$checksums = Get-Content -LiteralPath '.\SHA256SUMS' -ErrorAction Stop
foreach ($file in $files) {
    $pattern = '^[a-f0-9]{64}\s+\*?' + [regex]::Escape($file) + '$'
    $row = @($checksums | Where-Object { $_ -match $pattern })
    if ($row.Count -ne 1) { throw $file }
    $actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash
    if ($actual -ne $row[0].Substring(0, 64)) { throw $file }
    "OK  $file"
}
```

Expect six `OK` lines. Stop if any check fails. For the installer alone, use `Get-FileHash -Algorithm SHA256 -LiteralPath '.\Forge-AI-Studio-0.3.0-windows-x64.exe'` and compare all 64 characters with a trusted checksum.

The installer contains the application, CPython 3.12.16 and the core libraries. It obtains Electron 45.8.2 from GitHub, the PyTorch 2.16.0 CPU build from PyTorch, and NumPy 2.5.5, PyArrow 27.0.0, SentencePiece 0.2.3 and Pillow 13.0.0 from PyPI. The optional GPU runtime adds the CUDA 13.2 PyTorch build and 14 CUDA and NVIDIA packages including cuDNN. Setup checks for each local archive first. Models and third-party inference servers are separate.

## Install and launch

1. Open `Forge-AI-Studio-0.3.0-windows-x64.exe` and choose **English** or **Русский** in the first dialog. Review the terms. The selection applies to this run of setup. Windows may display native progress dialog controls in the system language.
2. Keep the CPU installation selected. For compatible NVIDIA hardware, you can optionally select CUDA after reviewing the [NVIDIA terms](https://docs.nvidia.com/cuda/eula/) and [cuDNN license](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html). You can also add CUDA later.
3. Choose a **new folder** on a local disk with a path up to 88 characters. The default is `%LOCALAPPDATA%\Programs\Forge AI Studio 0.3.0`. Avoid an existing application, project folder or cloud-synced drive.
4. Setup checks free space and local packages. It retrieves missing components over HTTPS from GitHub, PyTorch and PyPI. The progress window shows the current file, transferred data and verification stage. Use its cancel button to stop setup. If the network stalls, cancellation may wait for a server response.
5. Setup verifies file digests and performs a short runtime test. The complete application directory appears after verification. If the GPU runtime fails its check, the CPU installation stays available.
6. The final page can open Forge using the selected language. Later launches from `Forge AI Studio.exe` use the saved preference or the Windows language. Change the interface language in Settings. Start the Cats and dogs lesson with 48 CC0 photos. Use separate examples to evaluate real-world quality. Other tasks may require your own data or local weights.

Setup requests no administrator privileges. It creates no shortcuts, startup task or entry in Windows Installed apps. For later launches open `Forge AI Studio.exe` in the installation folder. The installation folder contains `FORGE-LICENSE.txt`, `FORGE-COMPONENTS.csv`, `FORGE-THIRD-PARTY.txt`, `FORGE-NOTICES.txt` and `FORGE-GUIDE.md`.

## Offline installation

1. Obtain the original archives on a connected computer. The [upstream.json](../desktop/upstream.json) manifest lists source URLs, SHA-256 digests and exact byte counts. For optional acceleration, also use [cuda.json](../desktop/cuda.json). Verify that your manifests belong to a trusted 0.3.0 distribution.
2. Place the archives **without extracting them** in `Forge-Packages` beside the installer. Preserve the decoded filenames. The torch wheel name uses a literal `+` for `%2B`. Follow each provider's terms when transferring files.
3. To forbid downloads, run in PowerShell

```powershell
& '.\Forge-AI-Studio-0.3.0-windows-x64.exe' /OFFLINE
```

Setup stops if a required archive is missing. The CPU installation stays available if only the optional CUDA step fails. Editing a manifest beside the installer cannot change its embedded digests. Local computation and tutorial photos work offline after installation. Catalog searches and new downloads need network access.

## Add CUDA later

[Device selection and CPU fallback](GPU.en.md)

Finish all jobs and close the studio. Reopen the same 0.3.0 installer, select NVIDIA CUDA, choose your existing **0.3.0** folder and confirm the addition. Setup checks the existing installation, the device and the separate CUDA runtime. The CPU runtime and library stay in place. Having an NVIDIA device does not guarantee driver compatibility.

The first launch with CUDA checks the added runtime files. A move or a change to large libraries triggers a new check, which can take longer. If the device or CUDA files are unavailable, the studio displays a warning and starts on CPU. Corruption of the primary Python interpreter or Forge backend stops startup.

To move to a new computer, transfer the installer and the verified original `Forge-Packages` archives. Repeat setup and select components for the new system. The `runtime-cuda` directory depends on the matching base installation, paths and driver.

## Local models and GGUF

Use **Settings → Local server → GGUF support** to add verified local ZIP files for llama.cpp on CPU and for export. See [Local models and GGUF](INSTALLER.en.md) for exact checksums, setup instructions and the option to connect to an existing API.

## Python exercises

Manual review requires no extra components. The optional [WASI checker](DATA.md#изолированные-тесты-python) requires two local archives and confirmation for each example. The pinned engine has [known issues](INSTALLER-AUDIT.md#дополнительная-проверка-python--optional-python-checks). Review untrusted code manually.

## Upgrade from 0.2.0 and roll back safely

1. Finish running jobs, close the previous version and create a separate backup of its library. Preserve linked external data and weights separately. Wait for all copying to finish.
2. Install Reforge into a new folder. The previous application stays in place. The default Reforge library is `%LOCALAPPDATA%\ForgeAIStudio\Data\Experiments\ForgeStudio`. If you changed the data location, verify the actual path before migrating.
3. Follow the [migration guide](MIGRATION.en.md). In **Storage → Import library**, choose the closed `ForgeStudio` folder containing `studio.sqlite3` and a separate, new destination. Review the plan, confirm the operation and choose **Copy and open**. Check the project list and linked files, then run a small test job in the copy. Changes do not sync between libraries.
4. To roll back, stop all Reforge jobs and close the application. Preserve new outputs separately. Open the previous version with its **original** library. New formats and projects do not migrate backwards automatically. Keep the original data separate from Reforge outputs.

## Removal and troubleshooting

Close the studio and run `Uninstall.exe` from the Reforge folder. Choose your language and confirm removal. You can cancel during the verification phase. Removal covers known release files with matching hashes. Projects, caches, edited files and unrelated files stay in place, so the application folder may remain on disk.

| Symptom | Action |
| --- | --- |
| Destination already exists | Choose a new folder that does not exist. To recover, install into a new neighboring folder. |
| Insufficient space | Check destination and temporary volumes. Models and project files require additional space. |
| Checksum error | Compare archive length and SHA-256 with the trusted manifest. Obtain that exact version again from the listed provider. |
| HTTPS unavailable | Use original archives with `/OFFLINE`. Setup accepts no alternate download locations or proxy settings. |
| Runtime check failed | Check Windows x64, Visual C++ x64, write permissions and the local path. Leave Windows protections enabled. |
| Removal interrupted | Finish jobs and close the application before retrying. Setup stops on an invalid index or a link to another location. |

Setup tests used original verified local archives for CPU and the optional CUDA runtime. The CUDA downloads were separately verified against the official manifests. Full online acquisition through the wizard and installation on a second PC remain unverified. [Distribution review](INSTALLER-AUDIT.md).
