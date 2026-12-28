# Reforge 0.3.0 test report

[Русский](TESTS.md) · [Guide](../README.md)

28 December 2026. Windows 11 x64. Clean profiles, temporary libraries, synthetic data and [48 CC0 photos](../examples/pets/LICENSE.md). The largest models were assessed by calculation. No training runs at hundreds of millions or billions of parameters took place.

## Scope

| Layer | Observation |
| --- | --- |
| Original 0.2.0 | 427 passed, 18 skipped in 154.06 s. A separate interpreter replaced an invalid interpreter reference for testing. |
| 0.3.0 before publication hardening | Isolated CPU run of `python -B -m pytest -p no:cacheprovider -q tests -rs --tb=short`. 892 passed, 18 skipped in 223.81 s. Third-party pytest plugin autoload was disabled. Three separate checks for documentation, links, screenshots and inventories passed after the reports were written. |
| UI | TypeScript, RU and EN builds and English literal coverage passed. [Localisation tests](../tests/test_studio_locale.py) checked unique keys and substitutions for numbers and filenames. |
| Packaged QA build | [Electron workflow](../tests/ui/release.mjs) in RU and EN. Eleven jobs per language, 300 language steps, 48 photos, 54 landscapes, DiT and pixel-identical replay. Instrumentation for this test was enabled only in the QA profile. |
| Final installer | Release profile. 71,480,955 bytes. SHA-256 `cbce8db975df86ca0db09da5faff1ceb32e60a77eec5d1f4c229b85f8fe99ae2`. [Packaging and removal](INSTALLER-AUDIT.md). |
| Earlier CPU compatibility run | 26/26 CPU checks in 21.10 s. [Migration](MIGRATION.en.md) preserved 35 original files, 120 records, chat and exports. Training resumed from step 3 to 8. |

Rows represent different test sets. Individual module checks are not added to the pytest total.

## Installed application

[installed_030.py](../tests/compat/installed_030.py) used the bundled interpreter and installed application files without remote debugging. All 12 jobs completed across two sessions in the same clean library for the final build. The service rejected a missing session key (401), a wrong Host and a null Origin (403).

1. The language model processed 1,536 tokens. The classifier trained for one epoch at 64 × 64 on the 48-photo example.
2. An unconditional U-Net of width 16 with two levels trained for four steps at RGB 16 × 16 using noise prediction. Its step 2 snapshot seeded a new version with a byte Transformer and token attention. Both the visual model and encoder stayed frozen. The bridge ran four steps at LR 0.003. The frozen parameter hashes matched.
3. Generation used the Russian word for mountains, seed 18, four steps and a 32 × 32 output. A full export, import and service shutdown followed. The next session returned the same pixel SHA-256, `6e48b5a7d2a81d2fa8de51dd10ea28f711e84cab38d31681801868ed2871f713`. This measures reproducibility. Prompt quality was assessed separately.

## Targeted checks after hardening

- 42 checks for document, archive and tensor import. 44 checks for the local session, redaction and distribution tools. Two checks covered CPU-only telemetry. The earlier full suite was retained as the baseline.
- [Basic and Pro](../tests/ui/modes.mjs) showed 5 and 13 language tools respectively. Switching to Pro enabled an optimizer change in both recognition and generation. AdamW → SGD survived a trip through Basic in both forms.
- [GPU runtime](GPU.en.md) with a small network trained from scratch, 100 steps BF16, validation 6/10, test 3/4. The independent [gallery](GALLERY.md) run used a frozen ResNet-18 for 20 epochs, validation 10/10 and test 4/4. No inference about larger datasets follows.
- The gallery version of Forge Pixel had 1,182,720 parameters. It trained for 600 steps on 54 captioned images at 48 × 32, batch size 12. Studio displayed the results at 768 × 512.

## Data experiments

- **[Language](LANGUAGE.en.md).** Two separate [routing examples](../tests/ui/text-examples.mjs), 154/19/19 rows per language. Each ran 300 steps on CPU. RU had 41,952 parameters and val_loss 0.013732. EN had 39,968 and 0.009211. Held-out routing scored 19/19 for each. The [extended check](../tests/ui/text-advanced.mjs) ran four steps of full SFT and four of LoRA. The adapter trained 2,048 of 44,000 parameters. The base hash matched. Changing a colour in a retrieval document changed the cited answer. Local distillation used four references and 52 cached logit tokens.
- **[Vision](VISION.en.md).** Cats and dogs, 34/10/4 split. Training from scratch scored 2/4 after two epochs. ResNet-18 transfer scored 9/10 validation and 4/4 test after three. Synthetic shapes produced mAP@0.5 of about 0.4563 and mIoU about 0.8565. The [interchange check](../tests/ui/vision-coverage.mjs) verified 48 frames with 97 objects in COCO, YOLO and Forge Vision and 48 masks. BLIP captioning used two synthetic examples and manual edits.
- **[First generator](IMAGING.en.md).** The Forge Pixel RGB multilayer perceptron projected a 1,024-element binary word vector. 466,176 parameters, 54 synthetic landscapes with English captions, 49/5 split, RGB 32 × 24. CPU, AdamW, FP32, 180 steps, seed 42, batch 8. Validation MSE was 0.01371449 at step 30 and 0.00468612 at step 180.
- **[Text conditioning](screenshots/imaging/report.json).** A separate small DiT used Flow Matching for 480 text-free steps, followed by save, frozen encoder attachment and 300 steps training 61,024 bridge parameters. All 45 frozen tensors were byte-identical. With matched noise, colour, shape and IoU ≥ 0.5 jointly passed for 19/80 before and 80/80 after training on new references for familiar phrases. [Unseen combinations](screenshots/imaging/composition/report.json) scored 1/80. [Circles](screenshots/imaging/transfer/report.json) scored 44/72 familiar and 0/36 new under strict criteria. A [small BERT](screenshots/imaging/transfer-bert/report.json) scored 49/72 and 9/36 on new seeds. All nine successes were a centred green circle. Reordering words scored 0/72 and 0/36. The guide details the methodology and limitations.
- **[Hardware](HARDWARE.en.md).** A separate PyTorch 2.16.0+cu132 environment verified FP32, FP16 and BF16 computations and gradients on an RTX 5070 Ti, compute capability 12.0. U-Net and DiT ran two steps each in [small GPU tests](screenshots/imaging/gpu-small.json). Figures for 626M, 798M and 1.32B parameters come from tensor shapes and resource estimates.

## Windows and stability

- The [UI matrix](../tests/ui/studio.mjs) included 320 width and navigation checks on 31 screens in two languages and themes. Another 108 checks used Electron display sizes from Full HD to 4K and 100–200% scaling. The 128 axe-core 4.14.1 checks found no remaining violations after fixes. Changing language preserved current input. [Screenshots](GALLERY.md) were visually reviewed.
- [Launch animation](../tests/desktop.mjs) passed normal, disabled, reduced-motion and skipped launches. Replay after optimisation took 3.617 s. At 1672 × 940 in software rendering, mean renderer CPU across eight nonzero readings fell from about 5.34% to 2.56%. The largest fraction of logo travel per sample fell from 15% to 11.4%. [Method](../tests/ui/splash-performance.mjs).
- [Recovery](../tests/test_reforge_recovery.py) after a worker exit code of 73 and after a truncated latest test checkpoint reproduced the uninterrupted runs' weights and loss on 640 tokens. A [desktop run](../tests/ui/recovery.mjs) paused at 222/450, restarted and completed with 226 unique measurements and four checkpoints. Memory and write failures were [injected](../tests/test_ml_training.py). A DiT with 1,199,212,044 parameters and a 63.4 GiB estimate was blocked before weight allocation.
- [Navigation](../tests/ui/text-stability.mjs) took a median 46 ms over 110 changes. Across 128 transitions without new jobs private renderer memory moved from 98.57 to 89.54 MiB. Renderer RSS grew from 270 to 307 MiB. This prompted a separate check on repeated Home visits.

### Returning Home and memory

Switching between chat and projects without Home settled near 168 MiB of renderer working set at 1000 × 620 and 174 MiB at 1672 × 941. Visiting Home 36 times without changing library contents reached 280 MiB. After releasing cover references, Chromium requested and decoded the same two WebPs again. Keeping the references produced no new requests in 30 visits. [Home.tsx](../frontend/src/pages/Home.tsx) now retains the two bundled illustrations and a noise texture. The cache accepts no user images.

| Software-rendered Electron check | Before | After |
| --- | ---: | ---: |
| 48 draft, settings dialog and language cycles, RSS after 5.4 s idle | 402.70 MiB | 178.59 MiB |
| 12 separate replies and navigation during generation, final RSS | 430.76 MiB | 207.62 MiB |
| Same 12 replies, final private memory | 130.56 MiB | 111.59 MiB |
| Slowest transition from chat through the queue to projects | 73 ms | 49 ms |

Run `--drafts` and `--sessions` separately. After the fix, the first test made zero additional cover requests. In the second, each answer released its worker. Chat, job and history polling stopped after navigation. From the third to the twelfth reply there were 505 DOM nodes and 213 event handlers. Service memory moved from 95.41 to 96.04 MiB. With conversation history accumulating, private renderer memory rose from 85.71 to 111.58 MiB. A short run cannot establish an upper bound or rule out a slow leak.

## Skipped

The 18 skips comprise five optional WASI checks, seven needing GGUF, the converter, Qwen or llama.cpp, one Llama, four Aurelius and one MyAI. Real external instances were unavailable for these checks. A generated stream stood in for a camera. Full online acquisition through the wizard, other computers and long, intensive training remain unverified. See [limits](LIMITS.en.md) and [security review](SECURITY-REVIEW.en.md).
