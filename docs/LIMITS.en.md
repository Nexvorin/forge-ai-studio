# Verified scope and limits

[Русский](LIMITS.md) · [Guide](../README.md)

As of 28 December 2026, Windows x64 build 0.3.0. All measurements refer to specific hardware and datasets. See the [test report](TESTS.en.md) for methods and skipped cases.

## Working paths

| Area | Verified scope |
| --- | --- |
| Startup and migration | Offline installation from six verified archives, short CPU jobs, restart and removal. Import of a copied synthetic 0.2.0 library, continued training and rollback. |
| Language | Custom text and conversations, tokenisation, a small Transformer, SFT, LoRA, local distillation, comparison, retrieval chat, export and reload. The two routing examples scored 19/19 each on a narrow training rule. |
| Recognition | Forge CNN and ResNet-18. Classification, boxes and semantic masks. Transfer was tested on 48 photos. A 4/4 test score cannot estimate general performance. Detection and segmentation used synthetic data. |
| Generation | Small U-Nets and DiTs trained from random weights with images only, with captions from the start or with text added later. Diffusion, Flow Matching, VAE, separate parameter groups, LoRA, image editing, masks, export and reload. |
| Monitoring | Live measurements, pause, stop, history, resume and recovery after a controlled worker interruption. Missing sensors are reported as unavailable. |

## Experimental capabilities

**Understanding captions.** One task with four familiar descriptions scored 80/80 on new references. Holding out combinations of colour, shape and position produced 1/80. A separate balanced circle test scored 0/36 on new combinations. A small BERT text module scored 9/36, all on the same combination. Transfer after changing word order was unconfirmed. Free text input is available. These results cannot predict performance on arbitrary topics, languages or compositions. [Measurements and examples](IMAGING.en.md).

**Scale.** Model shapes and parameter counts were checked on PyTorch's `meta` device without allocating weights. Counts were 625,949,583 for U-Net and 797,642,075 and 1,322,245,595 for DiT. Estimated memory for the largest DiT with FP32, AdamW, microbatch 1 and activation checkpointing was 45.597 GiB VRAM plus 44.986 GiB RAM, or 90.083 GiB RAM on CPU. No large training run was made. Estimates vary by configuration and may miss actual fragmentation. The engine uses one device. Distributed training and optimiser offload are unavailable. Resource, dimension, grid alignment and metadata budget checks remain in effect. Upscaling a saved file adds no detail.

**Interchangeable components.** Adding text to a visual model works with Forge U-Net and DiT. Selected configurations of CLIPTextModel, BertModel, T5EncoderModel and complete compatible Forge language models are supported. A separate narrow CIFAR-10 32×32 profile is available for external unconditional DDPM. There is no universal importer for arbitrary architectures, Stable Diffusion, FLUX or third-party LoRAs. Local BLIP captioning used two synthetic objects. Review each caption for your own photos. [Encoders](ENCODERS.en.md) · [BLIP](CAPTIONS.en.md).

## Unverified conditions and delivery constraints

- Windows 11 testing included a separate CUDA installation and a small training run on an RTX 5070 Ti. See [GPU setup](GPU.en.md). No second PC, complete online acquisition through the wizard or physical monitor switch was tested. Electron simulated different display sizes and scale factors.
- Tests used generated WebM and a synthetic video stream. No physical camera was activated. Codec availability depends on the Electron build.
- Controlled memory, storage and worker failures avoided exhausting physical memory or disk. Multi-hour runs, power loss and stability across all drivers were outside the tests.
- Optional WASI, real local GGUF and some external models were skipped. A separate local API server must be trusted independently. The older automatic Strata launch path is blocked. Use an already running compatible local API for that engine.
- The installer and app are unsigned. The Visual C++ x64 runtime is required. Binary application terms and model providers' licences differ. See the [distribution audit](INSTALLER-AUDIT.md) for dependency advisories.
- Speech synthesis, speech recognition, audio, video and 3D generation are future directions. This version provides a [built-in module contract](MODULES.en.md).
