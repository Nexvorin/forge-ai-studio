# Forge AI Studio 0.3.0 — Reforge

[Русский](RELEASE.md) · [Home](../README.md)

[**Download for Windows x64**](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-AI-Studio-0.3.0-windows-x64.exe) · [SHA256SUMS](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/SHA256SUMS) · [Install](INSTALL.en.md) · [Gallery](GALLERY.md)

Teach a model to tell cats from dogs, route a parcel from a short message or draw a landscape from a caption. The examples run locally on CPU without an account or writing code.

### What changed

- **Language.** Train a Transformer from scratch, fine-tune with SFT or LoRA, distill a teacher, compare replies and retrieve local passages.
- **Recognition.** Classify, detect or segment objects, edit labels and masks, train from scratch or transfer compatible weights and check images or video.
- **Image generation.** Use U-Net, DiT, VAE, diffusion and Flow Matching. Start with images alone, save the model, then attach text. You can also train on paired examples from the start and freeze individual components.
- **Training controls.** Basic and Pro expose different tools. Monitor the queue, learning curves and resources, save checkpoints and resume interrupted work.

### Install and upgrade

1. Setup and the application are **unsigned**. Verify the source and SHA-256. Keep Windows security protections enabled.
2. On Windows x64 with the Visual C++ x64 runtime, choose a new folder. CPU setup requires 3 GiB free and downloads 342 MB. Open **Forge AI Studio.exe** from that folder and select **Start lesson** on Home.
3. Optional NVIDIA CUDA 13.2 requires a compatible driver, another 10 GiB of free space and a 2.26 GB download. Reopen the same installer to add it. Test the GPU under Hardware and select it for your job.
4. Upgrading from 0.2.0? Back up the library, then open **Settings → Storage → Import library**. For rollback, use the original library with the old application.

**Forge-AI-Studio-0.3.0-windows-x64.exe** · 71,480,955 bytes

SHA-256 `cbce8db975df86ca0db09da5faff1ceb32e60a77eec5d1f4c229b85f8fe99ae2`

### Verification

Windows 11 checks included a clean setup from verified archives, removal, 12 CPU jobs, training a small model on one RTX 5070 Ti and CPU fallback. A second PC, a physical camera and a full online acquisition by the wizard were outside the tests. Billion-parameter configurations were assessed by calculation. Text conditioning remains limited on unfamiliar combinations.

[First project](QUICKSTART.en.md) · [CUDA](GPU.en.md) · [Test results](TESTS.en.md) · [Security](SECURITY-REVIEW.en.md) · [Limitations](LIMITS.en.md) · [Changes](../CHANGELOG.en.md)

[Application terms](../LICENSE.txt) · [Third-party notices](../THIRD_PARTY_NOTICES.md) · Electron uses FFmpeg (LGPL 2.1+). [Source and patches](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-0.3.0-FFmpeg-source.zip).
