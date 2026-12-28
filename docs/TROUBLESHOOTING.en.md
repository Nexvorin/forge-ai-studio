# Troubleshooting

[Русский](TROUBLESHOOTING.md) · [Guide](../README.md)

Open **Queue** with **Ctrl+J**. Check the stage, step and last update. Expand **How to fix this** when available. Before retrying, make sure the original job has stopped. Work on a copy when experimenting with data or weights.

## Installation and startup

| Symptom | What to check |
| --- | --- |
| Windows cannot identify the publisher | This build is unsigned. Check the source and all 64 characters of the SHA-256 digest using the [installation guide](INSTALL.en.md). Stop if the source is unknown or security software blocks the file. |
| The installation folder is occupied | Choose a short, unused local path for a fresh installation. When adding CUDA, select the existing, working **0.3.0** folder. Keep projects separate. |
| Offline or checksum mismatch | Check the version, size and name of each archive. The PyTorch filename must use `+` in place of `%2B`. Get the exact original from a trusted source, put it in `Forge-Packages` and follow the [offline instructions](INSTALL.en.md). |
| The app fails to open or loses its connection | Check free space, the Visual C++ x64 runtime and write access to the data folder. Allow the local service to start. If the window closed, reopen the app and check the queue. Keep router ports closed and security features enabled. |
| Older projects are missing | Check the path in **Settings → Storage**. Open a [verified copy](MIGRATION.en.md) of your 0.2.0 library in a separate folder. If a SQLite journal is detected, exit the old app normally. Leave journal files in place. |

## Data and training

| Symptom | Action |
| --- | --- |
| No supported files found | Try one UTF-8 TXT file, one folder per class or a `lake.png` and `lake.txt` pair. Check [formats](FORMATS.en.md), hidden double extensions, encoding and nesting. DOCX and PDF files need a text layer. |
| Too few examples after splitting | Check counts of corrupt files, duplicates, groups and classes. Add independent examples. Repeating one image can skew evaluation. |
| GPU or BF16 is unavailable | Run [diagnostics](HARDWARE.en.md). Check the selected card and PyTorch build. Try a small CPU run using FP32. You can add the verified CUDA component later. |
| Out of memory | Reduce the microbatch to one, then reduce resolution or context length. Increase gradient accumulation to keep the effective batch size. Try activation checkpointing. Review the estimate and available RAM or VRAM again. |
| The job remains queued | Check for a paused queue, active jobs, dependencies and GPU utilisation threshold. Review settings before resuming after migration or a crash. |
| Loss is no longer finite | Stop the run. Check inputs and labels. Try a lower learning rate and FP32 in a copy. Compare curves on the same validation split. |
| Cannot resume after a failure | Check the original data, tokenizer and settings. Try a [previous valid checkpoint](CHECKPOINTS.en.md) or start a new run from verified weights. Back up the library first. |

## Evaluating the result

- **Chat replies make no sense.** Try an example in the original format. Check the tokenizer and conversation template. With retrieval enabled, inspect whether the returned passages contain an answer. [Language models](LANGUAGE.en.md).
- **The classifier predicts one class.** Inspect the confusion matrix, label order and balance. Evaluate on another source. If the camera is unavailable, try a photo or WebM file. [Vision](VISION.en.md).
- **Different prompts give the same image.** Verify that the saved version contains an encoder and a trained bridge. Compare prompts with the same seed, sampler and step count. Then vary the seed. A fresh bridge deliberately keeps the output unchanged before training. [Adding text](ENCODERS.en.md).
- **Weights or an adapter are rejected.** Check architecture, base version, tensors and vocabulary. Ask the author for a supported export. Renaming a file does not convert it. [Limits](LIMITS.en.md).

When requesting help, share the version, stage, a short redacted message and a minimal example using invented data. Keep project databases, original documents and full logs private. [Report a security issue](../SECURITY.en.md).
