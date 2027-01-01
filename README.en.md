<div align="center">
  <img src="docs/v060/media/forge.svg" width="70" height="73" alt="">
  <h1>Forge AI Studio 0.6.0</h1>
  <p><strong>Design a network, train it on your PC and share it as a Windows app.</strong></p>
  <p><a href="README.md">Русский</a> · English &nbsp;·&nbsp; Windows x64 &nbsp;·&nbsp; CPU / NVIDIA CUDA</p>
  <a href="https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/Forge-AI-Studio-0.6.0-windows-x64.exe"><img src="docs/v060/media/download-en.svg" alt="Download Forge AI Studio for Windows x64" width="344" height="62"></a>
  <p><a href="https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.6.0">Release files</a> &nbsp;·&nbsp; <a href="INSTALL.md#english">Installation</a> &nbsp;·&nbsp; <a href="https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/SHA256SUMS.txt">SHA-256</a> &nbsp;·&nbsp; <a href="GUIDE.md#english">Guide</a> &nbsp;·&nbsp; <a href="CHANGELOG.en.md">What changed</a></p>
</div>

**Every tool is available at no charge on first launch.** Start on a CPU with the included examples. Local projects run without an account or a connection to an external model.

![Home with task cards, a first lesson and live machine statistics](docs/v060/media/studio-en.webp)

## Your first network in six steps

Open **Builder → Parcel labels → Start on CPU**. The goal is to predict a label colour from the destination city. The example contains 180 synthetic shipments. Training uses 144 examples, validation uses 18 to choose the best epoch, and a final 18 are held out for testing.

1. In **Data**, compare shipments with different parcel numbers.
2. In **Vocabulary**, build a vocabulary and apply it to the project.
3. In **Architecture**, follow the tensor shapes from the embedding to the output. Run a probe.
4. In **Training**, keep the CPU selected and start training.
5. In **Results**, compare predictions across epochs. Try a new parcel number for a familiar city.
6. In **Export**, save the weights and recipe or select **Build an app → Local chat**.

[Watch the workflow · 36-second MP4 in Russian](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/Forge-0.6.0-Builder.mp4) · [Start with Academy](GUIDE.md#first-launch)

![Layer inspector in the network graph](docs/v060/media/graph.gif)

| Architecture check | Training curves and predictions |
| --- | --- |
| [![Checking the network](docs/v060/media/network.webp)](docs/v060/media/network.webp) | [![Comparing epochs](docs/v060/media/curves.webp)](docs/v060/media/curves.webp) |

The CPU and CUDA runs of this build each matched 18 of 18 held-out answers. This exercise uses three known cities. Use an independent test set to assess your own task.

## What you can do

| Task | Tools and outputs |
| --- | --- |
| Train a language model | Prepare text, build a tokenizer, train from scratch, fine-tune on examples or preferences, use adapters and distil a teacher model. Compare answers, chat and search documents. |
| Compare architectures | Switch between the graph and layer table, check shapes and memory, revisit revisions, compare runs and set an AutoML budget. |
| Inspect photographs | Train a classifier, check mistakes, choose a confidence threshold and flag uncertain images for review. |
| Generate images | Prepare your own image and caption pairs, train on the examples and try a masked edit. |
| Work with audio and video | Speech recognition, voice tools, effects, denoising and short video sequences. Export an MP4 and the model weights separately. |
| Manage projects | Version datasets and models, queue jobs, resume from checkpoints, export reports, move a library and monitor RAM, VRAM and device load. |
| Personalise Studio | Basic and Advanced modes, 11 themes, custom palettes and adjustable effects. Background motion pauses during computation. |
| Connect an assistant | Review local plans, connect a compatible model server or use an external client via MCP. Inspect proposed steps and files before execution. |

## From a task to an app

Choose **Builder → 3D print inspection → Describe task**. The tutorial uses two views of each of 80 simulated parts. Compare AutoML candidates and inspect the confusion matrix. If the classifier misses defects, choose a cutoff on the validation set, then evaluate it on unseen parts. This example assigns one label to the entire image. Industrial use requires separate validation on real parts.

| Compare AutoML trials | Examine a missed defect |
| --- | --- |
| [![Three candidate networks](docs/v060/media/automl.webp)](docs/v060/media/automl.webp) | [![Confusion matrix and example](docs/v060/media/photo.webp)](docs/v060/media/photo.webp) |

![Export options and preview of a local chat app](docs/v060/media/export.webp)

**Weights and recipe** let you continue working on a model. **Build an app** pairs the model with a template. Choose a name, icon, language and the settings offered by that template.

- **Photo inspection** creates `Inspect.exe` for files or folders with CSV export.
- **Local chat** creates `Chat.exe`. The quality of answers depends on what the model has learned.
- **Local API** creates `Local API.exe` for same-machine requests and includes an example client.
- **Bot project** includes Telegram code and an offline test. Live operation requires network access, a bot token and an allowlist.

For the first three options, share **the whole folder** with the runtime, resources and notices. With weights included, recipients on compatible Windows x64 machines need no separate Studio or Python installation. Check redistribution rights for third-party weights and data.

<details>
<summary><b>Gallery and examples</b></summary>

| Prepare an image dataset | Themes and effects |
| --- | --- |
| ![Image generation project setup](docs/v060/media/generate.webp) | ![Colour and motion controls](docs/v060/media/style.webp) |

[Builder home](docs/v060/media/academy.webp) · [Archived classifier training GIF from the 0.3.0 interface](docs/screenshots/v030/training.gif)

</details>

## Installation and migration

- **Windows x64** with the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170). Allow 3 GiB of disk space for the base install and an additional 10 GiB for optional CUDA 13.2 on compatible NVIDIA hardware. Allow extra space for datasets and checkpoints.
- [Download setup](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.6.0/Forge-AI-Studio-0.6.0-windows-x64.exe) and [check SHA-256](INSTALL.md#english). The installer has no Windows publisher signature. Setup downloads approximately 390 MB of components plus about 2.26 GB if you choose CUDA. [Offline installation](INSTALL.md#english) is supported.
- Back up existing projects first. Install in a new folder. Use **Storage → Import library** to move a copy. See [library and rollback](GUIDE.md#library-and-rollback).

Model size and context depend on the architecture, available memory and training configuration. A memory estimate helps plan large runs. It cannot guarantee that a given job will fit.

## Documentation

[Verification results](docs/v060/CHECKS.md#english) · [Privacy](PRIVACY.en.md) · [Security](SECURITY.en.md) · [Terms of use](LICENSE.txt) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Commercial use is permitted. The 0.6.0 source code remains proprietary. Previously published development files in this repository belong to an earlier version. To install 0.6.0, use the Windows EXE on the [release page](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.6.0).
