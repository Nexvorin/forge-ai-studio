# Changelog

## 0.6.0 · Windows x64

[Русский](CHANGELOG.md) · [Download](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.6.0) · [Migration](INSTALL.md#english) · [Verification](docs/v060/CHECKS.md#english)

Changes since the previous public release, 0.3.0

- All tools are available on first launch. Local workflows require no account. Hardware and model design determine which training configurations are feasible.
- Builder combines data, vocabulary, graph editing, training, epoch comparisons and export. Save a recipe, branch a model and compare results.
- The 3D print inspection tutorial covers grouping photos by part, AutoML, threshold selection and a confusion matrix.
- Package a supported model as a Windows app. Choose photo inspection, local chat or a local API. A separate bot project template is also available.
- The training wizard covers language, vision, image generation, audio and short video sequences. Video export is fixed. Save the finished clip and the model weights separately.
- Added a project assistant, answer comparisons, teacher workflows, data preparation, revisions and a training queue.
- Studio includes Academy, 11 themes, custom palettes and automatic suspension of background motion during computation.
- CPU is included in the base install. An optional CUDA 13.2 environment is available for compatible NVIDIA hardware. Import an existing library into a new folder.

## 0.3.0 · Reforge · 28 December 2026

[Русский](CHANGELOG.md) · [Release notes](docs/RELEASE.en.md) · [Tests](docs/TESTS.en.md) · [Limits](docs/LIMITS.en.md)

### Added

- Three work areas on Home, light and dark themes, basic and advanced settings, persistent language and lesson progress, and a skippable, replayable launch animation.
- A guided tour and ten lessons linked to actual objects and completed jobs. Two local language examples and 48 open photographs for recognition.
- Classification, detection and semantic segmentation from scratch or with compatible transfer weights. Folder import, image validation, duplicate grouping, annotation editing, interchange, metrics, and evaluation on photos, video and an explicitly authorised stream.
- Forge Pixel, configurable U-Net and DiT, pixel and latent spaces, VAE, diffusion, Flow Matching, LoRA and interval previews. Image comparison and replay of saved recipes.
- Unconditional training, paired training and attaching a text encoder to a saved visual network. Configurable bridges, selective freezing, partial fine-tuning and component learning rates. Compatible local encoders and BLIP draft captions.
- Resource planning and monitoring, per-step and component charts, history, run comparisons and quick resume from Home. FP32, FP16 and BF16 diagnostics on the selected device.
- Windows x64 setup, separate NVIDIA acceleration, offline installation using verified archives, side-by-side installation and checked migration from 0.2.0.

### Fixes and hardening

- Home reuses two bundled covers and the noise texture. This eliminated repeated requests and decoding on return from chat. Renderer working set fell from 403 to 179 MiB in a 48-cycle test.

- Language switching preserves unsaved input. Revised translations and dynamic diagnostic substitution keep filenames, numbers, conversations and user data intact.
- Resolved conflicts between Home and chat styles, narrow-window clipping, focus issues and incorrect lesson highlighting. Reduced startup animation load and smoothed the handover.
- Metrics respect device selection and sampling boundaries. CPU jobs no longer attribute other GPU processes to themselves. Resumed runs do not duplicate steps. Error messages have expandable guidance.
- Checkpoint rotation verifies contents and hashes. Explicitly saved checkpoints are protected. Interrupted work can resume from a valid checkpoint.
- Library import checks path overlap, free space, content and links. Stricter handling of legacy checkpoints, archives, images and weights. Online file imports require a reference digest.
- The desktop session exchanges its secret over a private pipe. Network requests, IPC, camera access and executable loading are restricted. Session keys stay out of window URLs and state files. Diagnostic messages redact sensitive fields.

- Checked nested archive budgets, XML depth and BERT dimensions before tensor allocation. The API now rejects repeated Host, Origin, credential and content type headers and requires a JSON object.
- Added CUDA setup and CPU fallback instructions to device selection and verified the optional runtime in an isolated installation.

### Upgrading

Read [migration and rollback](docs/MIGRATION.en.md). Automatic Strata startup is disabled. Use a separately running local API. GGUF requires [verified optional components](docs/INSTALLER.en.md). Third-party model weights are excluded. The installer is unsigned.

## 0.2.0 · Public Beta

The [previous release](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.2.0) added Windows setup, dataset import, language experiments and local model workflows. [Previous guide and checksums](https://github.com/Nexvorin/forge-ai-studio/tree/v0.2.0) apply to that release.

## 0.1.0 · 24 December 2026

The original local studio provided dataset preparation, tokenization, training, a SQLite queue, workers, a desktop interface and inference. Later additions included distillation, model comparisons, teacher logits, user preferences, LoRA with NF4, pipelines and checked library copies.
