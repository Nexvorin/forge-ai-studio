<div align="center">

<img src="media/forge.svg" width="72" alt="Forge AI Studio">

# Forge AI Studio

**Train and test language models on your Windows PC**

[**Download for Windows x64**](https://github.com/Maxim555555/forge-ai-studio/releases/download/v0.2.0/Forge-AI-Studio-0.2.0-windows-x64.exe) &nbsp; • &nbsp; [v0.2.0 Public Beta](https://github.com/Maxim555555/forge-ai-studio/releases/tag/v0.2.0) &nbsp; • &nbsp; [Guide](GUIDE.md#english) &nbsp; • &nbsp; [Русский](README.ru.md)

</div>

Start with 192 fictional parcel requests. Train a small model on your CPU, then ask where a new parcel should go. The demo runs offline after setup, with no account or model download.

![English dashboard showing a completed 300-step training run, loss curve and memory usage](media/run-en.png)

## From data to a checkpoint

| Stage | What you can do |
| --- | --- |
| Prepare | Inspect examples, split your dataset, train a tokenizer and review memory estimates. |
| Train | Build a model or fine-tune a copy. Compare training and validation loss, watch hardware usage and resume from a checkpoint. |
| Distill | Connect a teacher, generate a small batch and review its answers before training a copy of the student. |
| Evaluate | Try a held-out question in chat, compare the answer with the reference and export a Forge bundle. |

## Install on Windows

1. Download the **EXE** above. The installer is **unsigned**. Keep Windows protection enabled. In the download folder, run the PowerShell command below and compare the result with [SHA256SUMS.txt](SHA256SUMS.txt).
2. Choose a short, empty local folder. Setup includes Python and checks five [upstream downloads](upstream.json) from GitHub, PyTorch and PyPI against SHA-256. If replacing a beta, back up your library, stop jobs and uninstall the old beta first.
3. Open **Home → First run → Train on CPU**. The tutorial runs for up to 300 steps or 45 seconds of training, plus preparation. Choose **Test in chat**, send the suggested question and reveal the reference answer.

```powershell
Get-FileHash .\Forge-AI-Studio-0.2.0-windows-x64.exe -Algorithm SHA256
```

![Chat with the parcel routing model and its reference answer](media/chat.png)

The example learns a single task. A correct answer here does not measure general language ability.

## System requirements

| | Recommended for the tutorial |
| --- | --- |
| OS and CPU | Windows 10 or 11, 64-bit x86 processor |
| Memory and disk | 8 GB RAM and 4 GB free space. Larger models need more. |
| Network | About 335 MB during setup, or [pre-downloaded archives](GUIDE.md#english). Catalog searches and external servers use the network. |
| Optional GPU | Experimental NVIDIA CUDA 13.2 support requires a compatible driver, internet access and 10 GiB free. |

Teacher models are separate. GGUF chat needs `llama-server`, GGUF export needs a converter. See the [guide](GUIDE.md#english) for setup, storage and removal. Closing the window leaves active jobs running.

## Feedback and licensing

[Report an issue](https://github.com/Maxim555555/forge-ai-studio/issues/new) with your Windows version, CPU or GPU, steps and expected result. Remove keys, private paths, logs with personal data and training samples before posting.

Free to use under the [application license](LICENSE.txt). This repository contains release materials only. GitHub’s automatic source archives contain these documents and images. Electron uses FFmpeg under LGPL 2.1 or later. [FFmpeg source kit](https://github.com/Maxim555555/forge-ai-studio/releases/download/v0.2.0/Forge-0.2.0-FFmpeg-source.zip) · [Third-party software](THIRD-PARTY.txt) · [Notices](NOTICES.txt) · [Changes](CHANGELOG.md#english)

