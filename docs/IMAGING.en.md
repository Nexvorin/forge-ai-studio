# Image generation in Forge AI Studio 0.3.0

[Русский](IMAGING.md) · [Local text encoders](ENCODERS.en.md) · [Experiment results](screenshots/imaging/report.json)

Open **Home → Image generation**. For a first CPU run, follow lesson 6 and select **Use practice set**. The app creates 54 synthetic landscapes locally. Open Settings, keep Forge Pixel and start training. Compare the samples from different steps. After training, generate an image with a caption from the gallery. Change one word while keeping the same seed.

To design a model, select **From scratch** and choose U-Net or DiT. **Pro** reveals additional settings. The designer counts weights and estimates resources before launch. Switching the interface language preserves your inputs and the original dataset captions.

## Preparing images and captions

1. Select local images or a folder you have permission to use. For paired examples, put `lake.png` and `lake.txt` next to each other. Enable reading matching TXT captions. Each UTF-8 file may contain up to 8 KiB and its caption up to 512 characters. Check the import summary for missing or invalid captions.
2. Forge accepts PNG, JPEG, BMP, WebP and static GIF up to 32 MiB and 24 MP per file. The longest side can be up to 16,384 pixels. Images are orientation-corrected and converted to RGB. Duplicate detection uses decoded pixels. Warnings flag nearly uniform frames, sides below 32 pixels and aspect ratios beyond 4 to 1. Small synthetic examples may trigger size warnings.
3. Review captions and comma-separated tags. Each image can have up to 24 tags, up to 48 characters each. Training appends tags to the caption. A compatible local BLIP model can propose captions. Review and correct them before training.
4. Choose a resolution group or the entire set. Group edits apply to later pages too. An image-specific edit overrides a group rule. Cropping precedes resizing. With aspect ratio preserved, an image fits inside the requested box. The editor accepts a box from 8 to 4,096 pixels per side. Training separately center-crops and fits each frame to the model grid. Check that the subject remains visible.
5. Save a new version. Originals and prior versions remain available. **Export dataset** writes PNG, TXT and metadata for transfer.

**Mouse editing example**. On a 192 × 144 image, drag a rectangle from 12.5% to 87.5% horizontally and 12.5% to 62.5% vertically. The 144 × 72 crop fits a 96 × 96 box at 96 × 48 with the aspect ratio preserved. Disable that option to obtain 96 × 96. Look for the size beside the preview. After saving, select the **96×48** group. Switching between groups preserves pending edits. To clear group tags, enable tag replacement and leave the field empty.

![Dragging a crop rectangle in the practice landscape gallery](screenshots/imaging/crop.en.png)

For large collections, select the folder. The initial scan limit of 100,000 images is adjustable. The on-disk index and paged gallery allow the worker to load only the requested batch. The training cache holds up to 512 tensors and 64 MiB of their pixel data. Allow 12 bytes per record for the training, validation and shuffle indices, about 11.45 MiB per million records. The RAM estimate also includes the CPU batch, captions and tokens. The worker refreshes the shuffle buffer in chunks of 65,536 indices. Validation reads one image at a time without copying the entire held-out split. Its sample limit affects the evaluation time. After a pause mid-evaluation, Studio repeats the measurement from the beginning at the saved weights. The chart keeps one point with the complete mean loss. Allow room for image copies, versions and checkpoints.

## Three U-Net and DiT workflows

| Goal | Settings | Check |
|---|---|---|
| Train on images alone | **From scratch** → **No text · images only** | Generate several samples **From noise** with different seeds. Prompt controls are hidden. |
| Train with captions from the first update | **From scratch** → UTF-8 Transformer, word hashing or a compatible local encoder | Compare familiar prompts with the same seed and reserve validation data. |
| Teach a saved visual model to follow prompts | Open an unconditional version → **Add text conditioning**, then choose paired data and an encoder | Start with **Bridge only**. Check the frozen-weight confirmation after training. |

If the first version used images without captions, return to Data and select or save a version with captions. The architecture, grid and VAE come from your selected unconditional version. A single annotated frame allows a run to start, but learning the association needs varied, consistent captions. Opening an imported encoder from Models prepares a DiT project using that encoder. Training requires an explicit start.

![Actual second-stage configuration. Only 8,544 bridge parameters are trainable. The local BERT encoder, DiT and VAE are frozen.](screenshots/imaging/bridge.en.png)

This screenshot shows a small local BERT integration test. The quantitative shape experiments below use a different model configuration and encoder.

### Architecture controls

- **U-Net**. Initial channels set the width. Each downsampling transition halves both sides and doubles channels. Choose the number of levels and residual blocks per level. Skip connections link matching resolutions. Zero attention heads disables bottleneck self-attention. Otherwise, the bottleneck width must be divisible by the number of heads.
- **DiT**. A patch is a square on the working grid. Its side must divide the width and height. Choose model width, depth, heads and MLP expansion. Width must be divisible by the number of heads. Both generators require widths divisible by four. Halving the patch side quadruples the token count and can increase the full attention matrix size by a factor of 16.
- **RGB or VAE**. After `L` VAE levels, divide both image dimensions by `2^L`. The generator's divisibility rules apply to this latent grid. For example, 256 × 256, three compression levels and a patch size of 2 give a 32 × 32 grid and 256 DiT tokens. Choose latent channels, initial VAE channels and block depth.
- **Text encoder**. Word hashing maps up to 128 words into a normalized 1,024-dimensional vector. Word order is lost and collisions are possible. The built-in Transformer processes UTF-8 bytes in order. Context includes a start token. Many non-ASCII characters require multiple bytes, so increase context if prompt endings are lost. You can connect compatible local CLIP, T5, BERT and Forge language models. See [import profiles and limitations](ENCODERS.en.md).
- **Projection and Cross-attention**. Projection averages the valid token features and maps them to a generator control vector. Cross-attention uses one timestep-dependent query over the masked text sequence. The bridge produces both the control vector and a low-rank spatial adjustment before the output layer. The control grid determines spatial resolution. A large grid rapidly increases the number of weights. The new output projections start at zero to preserve the original response.
- **Token-level cross-attention**. With the built-in Transformer or an external encoder, a separate query at each spatial position can attend to the valid text tokens. Bridge width must be divisible by its head count. DiT inserts the layer between self-attention and the MLP in every block. U-Net inserts it at every resolution on both paths and in the bottleneck. Multi-level U-Nets can skip the full working resolution. Each branch normalizes visual and textual features and starts with a zero output projection. The resource plan accounts for explicit attention scores and probabilities of size `heads × positions × tokens` per image if fused attention is unavailable.

### Objective and optimization

**Diffusion ε** trains U-Net or DiT to estimate the injected noise. Training uses 1,000 linearly spaced β values from 0.0001 to 0.02. Sampling supports [DDIM](https://arxiv.org/abs/2010.02502) with η = 0 and a stochastic variant with η = 1. **Flow Matching** uses a straight path `x(t) = (1 − t)x + t·z` from an image or latent `x` to noise `z`. The model learns the velocity `z − x`. Generation integrates backward in time. Euler evaluates the velocity once per step. Heun uses a second evaluation to refine it. See [Flow Matching](https://arxiv.org/abs/2210.02747).

The VAE encodes the mean and log variance, samples a latent and reconstructs RGB. Its objective combines reconstruction MSE and KL regularization with adjustable weights. Set a positive number of VAE-only initial steps to freeze it for the rest of the run. Zero trains the two parts jointly. Generator gradients stop at the latent. VAE-only previews show reconstructions. Compare losses within a single phase and objective.

The **learning rate** applies to the visual backbone. Override it independently for the encoder, bridge and VAE or restore the shared rate. Choose AdamW or SGD with momentum 0.9. For phases of at least two steps, linear and cosine schedules reduce the rate to 8% of its initial value. Single-step phases and constant schedules keep the starting rate. The training view has separate curves for each trainable component. In the CPU check with a starting bridge rate of 0.005, both the **LR · bridge** chart and the summary showed 0.0004 at step 3 of 3. **Fine-tuning** lets you freeze individual components, train the visual output block only or update all visual layers. When adding text, keep the new bridge trainable. Freezing a newly initialized built-in Transformer gives fixed random features. For unfamiliar language, train the encoder or connect a pretrained one.

**Batch size** controls how many images are processed at once. Each update uses `batch size × accumulation` examples. If memory is tight, reduce the batch, increase accumulation, enable activation recomputation or shrink the grid. Automatic batch planning may reduce the requested batch to one. External encoders can retain activations for all their layers even when the generator uses recomputation. Use FP32 on CPU. Compatible NVIDIA GPUs support FP32, BF16 and FP16. FP16 enables gradient scaling. For non-finite values, reduce the learning rate and try FP32. See [PyTorch mixed precision](https://docs.pytorch.org/docs/2.16/amp.html).

**Validation** reserves 10% of the dataset by default, ordered by decoded-pixel hash and rounded down. Training keeps at least one example and, if needed, the only annotated frame. Each measurement evaluates the first 32 held-out images or the chosen limit, one at a time to bound memory. Zero percent disables validation. Compare the chart with fixed-seed samples. Rising validation loss while training loss falls may indicate memorization.

### Checkpoints and versions

- Set preview frequency, sampling steps per preview and checkpoint frequency. Pausing saves the last completed update. A partially accumulated update is replayed. Two rotating Safetensors checkpoints retain trainable weights and optimizer state. Resuming the same job requires unchanged data, settings and source versions. A damaged latest checkpoint triggers an attempt to load the previous valid one.
- For staged training, set **Save separate version at step** after any VAE-only phase and before the final step. Zero disables the extra copy. Select **Open version** or use Models. You can also use a completed model. A new assembly starts with a fresh optimizer. The saved visual model stays available separately. Frozen parameters are checked by name, shape and bytes before training and again before publication to your local library.
- Lesson 7 creates a [LoRA](https://arxiv.org/abs/2106.09685). Choose the base version and rank. Training updates low-rank matrix pairs in supported linear projections. At sampling time, strength 0 disables the update and 1 applies the learned adjustment. Forge matches the base configuration and SHA-256. **Merge into a copy** exports a standalone model with the selected strength and preserves both originals.

Native U-Net and DiT support both modes. **Fine-tuning** lets you choose components and the visual output block. **LoRA** freezes the original parameters and trains extra matrices in supported Forge linear layers, including the bridge. This adapter leaves convolutions, the VAE and layers inside external encoders unchanged. For an adapted projection of shape `a × b`, rank `r` adds `r × (a + b)` parameters. A high rank may erase the memory savings.

The [portability check](../tests/test_imaging_roundtrip.py) exercised rank-2 LoRA training, separate export, reattachment and merging into a copy at strength 0.65 on both architectures with a VAE and token-level attention. At zero strength the result matched the original base exactly. The merged matrices matched the expected values. The test allowed up to one intensity level per PNG channel between active and merged adapters to account for rounding order.

## Generating, comparing and transferring images

Enter the main prompt and optionally describe unwanted features. At guidance 1, only the main prompt contributes. Above 1, the model moves away from the negative prompt but cannot guarantee removal. Excessive guidance can distort colours and outlines. Values between 0 and 1 blend both predictions. At 0, only the prediction for the second field contributes, even if it is empty. The **Empty caption fraction** exposes the model to unconditional examples during training. See [classifier-free guidance](https://arxiv.org/abs/2207.12598).

For **Image to image**, select a file or choose **Use as input** in the gallery. Denoising strength sets the starting noise level. At strength `s < 1` the result also blends with the source using a generated fraction of `1 − (1 − s)²`. For **Inpainting**, brush over the target area. Use the eraser, undo and redo as needed. Arrow keys move the brush and Space paints. Unmasked pixels match the cropped input at the requested output resolution. Use the before/after slider to compare them.

Drag the divider directly on the image or use the slider with the keyboard. **Before** and **After** show the corresponding side in full. **Compare with** also lists saved results of the same dimensions, so you can compare different LoRA strengths or prompts. The viewer uses resized previews.

![Comparing an image-to-image result with its original input](screenshots/imaging/compare.en.png)

Set the seed, sampler, 1–1,000 steps and PNG resolution. U-Net and DiT accept sides from 8 to 16,384 pixels up to 24 MP total. Forge Pixel and external DDPM dimensions must be multiples of eight. Each PNG is limited to 32 MiB. Increasing output size interpolates existing detail. **Restore settings** fills the form. **Repeat with these settings** reuses the stored recipe and input copy from the library. Results may differ numerically across devices or library versions.

PNG export includes `result.png` and `settings.json` with prompts, settings, hashes and mask geometry. It omits the original path and source photo. For model transfer, retain the whole folder with `manifest.json`, `model.safetensors` and, for external encoders, the `encoder` tokenizer directory. A separate LoRA requires `adapter.safetensors` and the matching base on the destination machine. Use **Connect model**. The metadata preview shows the profile, parameter count, weight file size, estimated RAM and disk space including headroom. The worker verifies tensor contents and native export checksums during import. Confirm redistribution rights for each component and review captions before sharing files.

## Architecture choices and compatibility

[U-Net](https://arxiv.org/abs/1505.04597) preserves spatial information through skip connections between resolutions. In Forge, time and text modulate scale and shift in residual blocks. [DiT](https://arxiv.org/abs/2212.09748) lets the user vary patch size, depth and width independently. Forge uses two-dimensional sinusoidal positions and adaptive normalization with zero-initialized modulation in the Transformer blocks. [VAEs](https://arxiv.org/abs/1312.6114) and [latent diffusion](https://arxiv.org/abs/2112.10752) allow fewer spatial tokens. Limited compression raises attention costs. Excessive compression may lose details.

[PixArt-α](https://arxiv.org/abs/2310.00426) separates learning the visual distribution from alignment with captions. Forge uses that principle to save a visual model and add text later. The compact bridge uses one time query with a spatial residual before the output layer. The token-level variant lets different regions attend to different words. Its computation increases with spatial resolution and text length. Either bridge can train separately to reduce optimizer memory. Zero-initialized outputs preserve the original function at attachment, drawing on the zero-output branches used in [ControlNet](https://arxiv.org/abs/2302.05543). These native networks do not directly accept PixArt, ControlNet, Stable Diffusion, SDXL or FLUX checkpoints.

Computation uses [PyTorch for Windows](https://pytorch.org/get-started/locally/) under a [BSD-style license](https://github.com/pytorch/pytorch/blob/main/LICENSE). [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) and [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) handle images and arrays. The [Safetensors format](https://huggingface.co/docs/safetensors/index) is distributed under [Apache 2.0](https://github.com/huggingface/safetensors/blob/main/LICENSE). Import checks the schema, allowed types, tensor names, shapes and finite values. Pickle, external Python files and model-supplied code are disabled. The format does not establish provenance. Check third-party model licenses separately.

**Compatibility and memory**. The engine shares PyTorch modules across CPU and compatible NVIDIA GPUs. [SDPA](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html) can use accelerated attention kernels when supported by device, mask and dtype. The estimate includes explicit attention matrices as a fallback. FP32 weights alone require four bytes per parameter. Gradients, AdamW state, activations and temporary copies add to that cost. Review the estimate for the selected configuration before each run.

The tested build used PyTorch 2.16.0+cu132, Pillow 13.0.0 (MIT-CMU), NumPy 2.5.5 (primarily BSD-3-Clause) and Safetensors 0.8.0. Local encoder checks used [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [Tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE) and [SentencePiece](https://github.com/google/sentencepiece/blob/master/LICENSE) under Apache 2.0. Binary distributions bundle other components with their own licenses. The DDPM compatibility layer is implemented directly in PyTorch and does not require installing Diffusers.

For local import, Forge displays the source, total size of required files and available memory. Filenames cannot establish the license of a particular local copy. Check with the author before importing. If equipment is limited, try a small CPU practice model starting with 2–5 steps and batch size 1, or train only a bridge to an existing network.

### Unconditional DDPM import

Forge accepts a limited [Diffusers UNet2DModel](https://huggingface.co/docs/diffusers/main/en/api/models/unet2d) profile for [google/ddpm-cifar10-32](https://huggingface.co/google/ddpm-cifar10-32/tree/main). The folder must contain `config.json`, `scheduler_config.json` and `diffusion_pytorch_model.safetensors`. This is a 32 × 32 RGB model with a linear schedule, ε prediction and no text input. It supports generation, fine-tuning and LoRA on supported projections. Adding a text bridge is available for native U-Net and DiT models.

The [published weight file](https://huggingface.co/google/ddpm-cifar10-32/blob/main/diffusion_pytorch_model.safetensors) is about 143 MB. The published model lists Apache 2.0. Checks covered the 328 tensor names and shapes in its public header and 35,746,307 parameters on the virtual `meta` device. Local synthetic weights with reduced width exercised import, generation and adaptation. The full public weights were never downloaded. Output parity with the full original remains unverified. The image generation module has no built-in network downloader.

## What was measured on small models

### Practice landscapes

Forge Pixel is a separate fully connected network conditioned on the noisy image, time and hashed words. It predicts clean RGB on a 16–48 grid in increments of 8 with a hidden width of 64–256 in increments of 32. The 54 English-captioned landscapes used three palettes, three terrain types and six variations per combination. Training used 49 images and validation used 5. Settings were 32 × 24, width 128, 466,176 parameters, 180 AdamW steps, batch 8, seed 42, CPU FP32. Validation MSE was 0.01371449 at step 30 and 0.00468612 at step 180. This measures reconstruction error on a small set. It gives no estimate of open-ended image quality.

| violet mountains | turquoise waves | coral valley |
|---|---|---|
| ![Mountains](screenshots/examples/violet-mountains.png) | ![Waves](screenshots/examples/turquoise-waves.png) | ![Valley](screenshots/examples/coral-valley.png) |

### Color and shape control

The [reproducible experiment](../tests/test_imaging_semantics.py) uses purpose-created synthetic images only. An unconditional DiT with Flow Matching trained on 64 distinct 16 × 16 frames using two CPU threads and seed 15. Patch size 2, width 48, two blocks, four heads and 2× MLP expansion. Visual pretraining without captions or VAE used 480 updates, batch 8 and initial learning rate 0.003. The visual backbone contains 76,380 parameters. Its SHA-256 was `4aecff52a7b753255f454d0af124e4585e1d569d5394dc088696c4de802ebd94`.

A newly initialized, frozen byte Transformer used width 32, one block, four heads and context 32 bytes. It has 21,024 random parameters and no language pretraining. Immediately after attachment the outputs for four identical noise/timestep inputs were bitwise equal to the original model, with maximum difference zero. Adding captions to the same 64 scenes, training updated only the 61,024 parameters of a time-query Cross-attention bridge with width 64 and an 8 × 8 control grid. The second stage used 300 updates, initial rate 0.004 and 10% empty captions. All 45 frozen tensors matched byte for byte after export and reimport. The frozen parameter digest before and after was `b123700a382b12947849303b9c3f8de56d9f42d1b4c4133d3eec519b76386416`.

Evaluation generated 80 additional target images with new positions, shades and sizes. Pixel hashes were unique and disjoint from training. The evaluation used **four familiar combinations of words and 20 shared seeds from 1001 to 1020**. Each unconditional image was evaluated against all four targets at its seed. The adapted generator received each corresponding prompt. Sampling used Euler with 16 steps and guidance 3.

| Criterion | Before attachment | After bridge training |
|---|---:|---:|
| Correct color | 40 / 80 | 80 / 80 |
| Correct shape and IoU ≥ 0.5 | 38 / 80 | 80 / 80 |
| Both criteria | 19 / 80 | 80 / 80 |
| Mean IoU with the new target mask | 0.5823 | 0.7464 |

Foreground pixels meet `max(R, B) − G ≥ 80`. Color needs at least eight such pixels and the requested channel to exceed its counterpart by more than 40 in at least 75% of them. The predicted shape is the one with higher mean mask overlap against training silhouettes. Its intersection divided by the union with the unseen reference mask (IoU) must also be at least 0.5. See the [80 individual measurements](screenshots/imaging/measurements.json) and [run summary](screenshots/imaging/report.json).

These are the first and last seeds. Original 16 × 16 PNGs are enlarged for display only. Noise and contour differences remain visible. The test covers two properties with four known prompts. It does not establish novel combinations, open language understanding or photorealism.

| Seed | No text | red square | red triangle | blue square | blue triangle |
|---|---|---|---|---|---|
| 1001 · generated | <img src="screenshots/imaging/1001-unconditional.png" alt="Unconditional sample" width="100"> | <img src="screenshots/imaging/1001-0-generated.png" alt="red square" width="100"> | <img src="screenshots/imaging/1001-1-generated.png" alt="red triangle" width="100"> | <img src="screenshots/imaging/1001-2-generated.png" alt="blue square" width="100"> | <img src="screenshots/imaging/1001-3-generated.png" alt="blue triangle" width="100"> |
| 1001 · target | — | <img src="screenshots/imaging/1001-0-reference.png" alt="red square" width="100"> | <img src="screenshots/imaging/1001-1-reference.png" alt="red triangle" width="100"> | <img src="screenshots/imaging/1001-2-reference.png" alt="blue square" width="100"> | <img src="screenshots/imaging/1001-3-reference.png" alt="blue triangle" width="100"> |
| 1020 · generated | <img src="screenshots/imaging/1020-unconditional.png" alt="Unconditional sample" width="100"> | <img src="screenshots/imaging/1020-0-generated.png" alt="red square" width="100"> | <img src="screenshots/imaging/1020-1-generated.png" alt="red triangle" width="100"> | <img src="screenshots/imaging/1020-2-generated.png" alt="blue square" width="100"> | <img src="screenshots/imaging/1020-3-generated.png" alt="blue triangle" width="100"> |
| 1020 · target | — | <img src="screenshots/imaging/1020-0-reference.png" alt="red square" width="100"> | <img src="screenshots/imaging/1020-1-reference.png" alt="red triangle" width="100"> | <img src="screenshots/imaging/1020-2-reference.png" alt="blue square" width="100"> | <img src="screenshots/imaging/1020-3-reference.png" alt="blue triangle" width="100"> |

### Token-level attention on the same task

The saved visual model, noise, target masks, random frozen encoder and optimization schedule match the experiment above. Only the bridge mechanism changed. In each of two DiT blocks, 64 spatial queries use four heads over the valid text tokens. The bridge has width 64 and 21,280 trainable parameters. Its initial maximum output change was zero. All 45 frozen tensors matched through export and reimport. The [report](screenshots/imaging/token-attention/report.json) and [80 measurements](screenshots/imaging/token-attention/measurements.json) show 80/80 joint successes and mean IoU 0.7036, compared with 0.7464 for the previous bridge. One small trial cannot establish an architectural advantage. The samples below use seed 1001.

| Bridge | red square | red triangle | blue square | blue triangle |
|---|---|---|---|---|
| Time query | <img src="screenshots/imaging/1001-0-generated.png" alt="red square" width="100"> | <img src="screenshots/imaging/1001-1-generated.png" alt="red triangle" width="100"> | <img src="screenshots/imaging/1001-2-generated.png" alt="blue square" width="100"> | <img src="screenshots/imaging/1001-3-generated.png" alt="blue triangle" width="100"> |
| Token-level | <img src="screenshots/imaging/token-attention/1001-0-generated.png" alt="red square" width="100"> | <img src="screenshots/imaging/token-attention/1001-1-generated.png" alt="red triangle" width="100"> | <img src="screenshots/imaging/token-attention/1001-2-generated.png" alt="blue square" width="100"> | <img src="screenshots/imaging/token-attention/1001-3-generated.png" alt="blue triangle" width="100"> |

### Unseen combinations of familiar words

A [separate experiment](../tests/test_imaging_composition.py) changed the dataset. Three colors, two shapes and two positions produce 12 combinations. **Both stages excluded** red squares in either position, green squares on the left and blue triangles on the right. Each of the remaining eight combinations had eight training images. Every individual color, shape and side occurred in training. The time-query bridge used the same 480 + 300 step budget, CPU FP32, two threads, seed 15. The two training jobs took 7.047 and 4.735 seconds in this run. The initial result was unchanged at attachment and all 45 frozen tensors matched byte for byte. Weight hashes and settings are in the [report](screenshots/imaging/composition/report.json).

Every combination used the same 20 seeds, 1001 through 1020, and 20 new targets. The evaluator selects pixels whose strongest channel exceeds the runner-up by at least 80. At least eight such pixels must exist and 75% must favor the requested color. Shape uses the higher mean IoU with centered training masks, at least 0.5. For position, the mean x-coordinate on the 0–15 grid must be below 7 for left or above 8 for right. Joint success also requires IoU of at least 0.5 with the original uncentered target.

| Combinations | Joint before | Color after | Shape | Position | Color and shape | Joint after | Mean IoU after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar | 7/160 | 115/160 | 90/160 | 140/160 | 68/160 | 68/160 | 0.5724 |
| Unseen | 0/80 | 39/80 | 41/80 | 62/80 | 11/80 | 1/80 | 0.5164 |
| Red square subset | 0/40 | 36/40 | 12/40 | 22/40 | 11/40 | 1/40 | 0.3363 |

**Transfer to unseen combinations was weak.** All 20 green square left prompts produced a shape classified as blue square left. The only joint success on an unseen description was red square left at seed 1012 with IoU just 0.507 and a noisy contour. The table shows the first seed, this borderline case and the last seed. The familiar `blue square left` prompt serves as a comparison. The dataset, object size and criteria differ, so prompt novelty alone cannot explain the difference from the original 80/80. See [all 240 measurements](screenshots/imaging/composition/measurements.json).

| Seed | red square left | red square right | green square left | blue square left | blue triangle right |
|---|---|---|---|---|---|
| 1001 | <img src="screenshots/imaging/composition/1001-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition/1001-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition/1001-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition/1001-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition/1001-11-generated.png" alt="blue triangle right" width="95"> |
| 1012 | <img src="screenshots/imaging/composition/1012-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition/1012-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition/1012-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition/1012-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition/1012-11-generated.png" alt="blue triangle right" width="95"> |
| Target 1012 | <img src="screenshots/imaging/composition/1012-0-reference.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition/1012-1-reference.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition/1012-4-reference.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition/1012-8-reference.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition/1012-11-reference.png" alt="blue triangle right" width="95"> |
| 1020 | <img src="screenshots/imaging/composition/1020-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition/1020-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition/1020-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition/1020-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition/1020-11-generated.png" alt="blue triangle right" width="95"> |

To reproduce these experiments from the project root with dependencies installed, run `python -B tests/test_imaging_semantics.py` for the first experiment. Add `--token-attention` for token-level attention. Run `python -B tests/test_imaging_composition.py` separately for unseen combinations. Each run creates a fresh isolated library and stores its PNGs, settings and measurements under `build/reforge/imaging-test`.

### Repeating the unseen-combination test with token-level attention

The [repeat experiment](screenshots/imaging/composition-tokens/report.json) changed only the bridge. Both stages kept the same dataset, seeds, optimizer, learning rates and update budget. The original weights had the same SHA-256. All 45 frozen tensors matched, as did the 240 targets and unconditional scores. The criteria are identical to the table above.

| Combinations | Color | Shape | Position | Color and shape | Joint | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|
| Familiar | 128/160 | 62/160 | 125/160 | 60/160 | 54/160 | 0.4335 |
| Unseen | 31/80 | 23/80 | 44/80 | 6/80 | 1/80 | 0.3432 |
| Red square subset | 6/40 | 18/40 | 34/40 | 1/40 | 0/40 | 0.4309 |

Both bridges met the full criterion for only one of 80 held-out prompt/seed pairs. For token-level attention the sole success was green square left at seed 1019 with IoU 0.6040. Some prompts produced nearly empty images. Others confused the colors. **Neither bridge demonstrated reliable generalization to unseen combinations within this budget.** The comparison shows the two seeds with the sole successful novel combinations. See [all 240 token-level measurements](screenshots/imaging/composition-tokens/measurements.json).

| Seed · bridge | red square left | red square right | green square left | blue square left | blue triangle right |
|---|---|---|---|---|---|
| 1012 · time query | <img src="screenshots/imaging/composition/1012-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition/1012-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition/1012-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition/1012-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition/1012-11-generated.png" alt="blue triangle right" width="95"> |
| 1012 · token-level | <img src="screenshots/imaging/composition-tokens/1012-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition-tokens/1012-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition-tokens/1012-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition-tokens/1012-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition-tokens/1012-11-generated.png" alt="blue triangle right" width="95"> |
| 1019 · time query | <img src="screenshots/imaging/composition/1019-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition/1019-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition/1019-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition/1019-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition/1019-11-generated.png" alt="blue triangle right" width="95"> |
| 1019 · token-level | <img src="screenshots/imaging/composition-tokens/1019-0-generated.png" alt="red square left" width="95"> | <img src="screenshots/imaging/composition-tokens/1019-1-generated.png" alt="red square right" width="95"> | <img src="screenshots/imaging/composition-tokens/1019-4-generated.png" alt="green square left" width="95"> | <img src="screenshots/imaging/composition-tokens/1019-8-generated.png" alt="blue square left" width="95"> | <img src="screenshots/imaging/composition-tokens/1019-11-generated.png" alt="blue triangle right" width="95"> |

To repeat this comparison, run `python -B tests/test_imaging_composition.py --token-attention`.

### Balanced test of colour and position

Every example shows one circle. Three colours and three locations give nine combinations. Both training stages exclude `red circle left`, `green circle center` and `blue circle right`. Each colour and each location occurs in 20 training images, with 10 per familiar combination. The background stays constant. A given variation shares the same radius, shade and small offsets across all combinations. There are no flips or other augmentations.

The single run took 17.953 seconds on CPU with two threads and FP32. We used the same DiT, Flow Matching, seed 15 and batch size 8. The 480 unconditional steps were followed by 300 steps training only the token-level bridge with a randomly initialized frozen byte Transformer. We used AdamW with cosine decay and learning rates of 0.003 and 0.004. The initial maximum output difference was zero. After export and import all 45 frozen tensors matched byte for byte.

Each prompt used the same seeds 1001–1012, 16 Euler steps and guidance 3. The generator receives only text and noise. A separate reader with no prompt access selects foreground pixels whose largest and second-largest RGB channels differ by at least 80. At least eight such pixels are required. The colour needs 75% of votes. The foreground centroid determines the horizontal third. Full success also requires a mask IoU of at least 0.5 against an independent target.

| Combinations | Colour | Position | Both | Full criterion | Mean IoU |
|---|---:|---:|---:|---:|---:|
| Familiar, before | 18/72 | 22/72 | 8/72 | 1/72 | 0.1630 |
| Familiar, after | 71/72 | 71/72 | 71/72 | 44/72 | 0.4944 |
| Excluded, before | 9/36 | 11/36 | 1/36 | 0/36 | 0.1630 |
| Excluded, after | 8/36 | 11/36 | 7/36 | 0/36 | 0.1824 |

A second check changed exactly one word at the same seed. For paired familiar prompts both outputs passed the full criterion in 16/36 colour changes and 14/36 location changes. With an excluded phrase in the pair both scores fell to 0/72. For the red circle on the left, both attributes matched in 6/12 cases, with at best 0.473 IoU among these. The green circle in the centre missed the eight-pixel threshold 11/12 times and the blue one on the right missed it all 12 times. These examples show the first and last seeds, with independent targets for seed 1001 in the first row.

| Seed | Before | red circle left | green circle left | green circle center | green circle right | blue circle right |
|---|---|---|---|---|---|---|
| Target 1001 | — | <img src="screenshots/imaging/transfer/1001-0-reference.png" alt="red circle left" width="85"> | <img src="screenshots/imaging/transfer/1001-3-reference.png" alt="green circle left" width="85"> | <img src="screenshots/imaging/transfer/1001-4-reference.png" alt="green circle center" width="85"> | <img src="screenshots/imaging/transfer/1001-5-reference.png" alt="green circle right" width="85"> | <img src="screenshots/imaging/transfer/1001-8-reference.png" alt="blue circle right" width="85"> |
| 1001 | <img src="screenshots/imaging/transfer/1001-unconditional.png" alt="No prompt" width="85"> | <img src="screenshots/imaging/transfer/1001-0-generated.png" alt="red circle left" width="85"> | <img src="screenshots/imaging/transfer/1001-3-generated.png" alt="green circle left" width="85"> | <img src="screenshots/imaging/transfer/1001-4-generated.png" alt="green circle center" width="85"> | <img src="screenshots/imaging/transfer/1001-5-generated.png" alt="green circle right" width="85"> | <img src="screenshots/imaging/transfer/1001-8-generated.png" alt="blue circle right" width="85"> |
| 1012 | <img src="screenshots/imaging/transfer/1012-unconditional.png" alt="No prompt" width="85"> | <img src="screenshots/imaging/transfer/1012-0-generated.png" alt="red circle left" width="85"> | <img src="screenshots/imaging/transfer/1012-3-generated.png" alt="green circle left" width="85"> | <img src="screenshots/imaging/transfer/1012-4-generated.png" alt="green circle center" width="85"> | <img src="screenshots/imaging/transfer/1012-5-generated.png" alt="green circle right" width="85"> | <img src="screenshots/imaging/transfer/1012-8-generated.png" alt="blue circle right" width="85"> |

**This run did not demonstrate transfer to new combinations.** See the [settings, timing and scores](screenshots/imaging/transfer/report.json) and [108 measurements with image digests](screenshots/imaging/transfer/measurements.json). To repeat, run `python -B tests/test_imaging_transfer.py`. The trial stops after 55 seconds and may time out on a slower CPU.

### Individual words and word order

The second prespecified trial uses local BERT on the same task. Its random weights, initialized with seed 321, stay frozen. The WordPiece vocabulary comes entirely from the six training captions and contains seven words plus four special tokens. The encoder has one layer, four heads, width 32, a context of 32 and 14,208 parameters. It uses no downloaded weights and has no built-in information about colours or locations. All word-to-image associations must come from the 60 training pairs.

One 29.906-second CPU run produced an unconditional model with the same SHA-256. All 108 original images, references and baseline measurements matched in the first comparison. The bridge still has 21,280 trainable parameters and initially left the output unchanged. All 51 frozen tensors matched byte for byte after training and reimport. A second evaluation used new seeds 2001–2012, new references and two orders of the same words, such as `green circle center` and `center green circle`. The two orders shared the same noise and target in each pair.

| Prompts | Familiar, full criterion | Excluded, both attributes | Excluded, full criterion | Mean IoU, excluded |
|---|---:|---:|---:|---:|
| Seeds 1001–1012 | 51/72 | 18/36 | 10/36 | 0.3008 |
| Seeds 2001–2012 | 49/72 | 18/36 | 9/36 | 0.2860 |
| Seeds 2001–2012, location first | 0/72 | 9/36 | 0/36 | 0.0580 |

**Transfer was partial.** The green circle in the centre accounts for nine of ten successes in the first group and all nine in the second. The red one on the left passed once, the blue one on the right never passed. At the new seeds, changing one word with an excluded phrase in the pair yielded two successful images for 12/72 colour changes and 13/72 location changes. At seed 2001 the green circle on the left, in the centre and on the right scored 0.581, 0.643 and 0.622 IoU. With the location first, the centre circle broke up into scattered patches, with 0.295 IoU. [Seed 2001 without text](screenshots/imaging/transfer-bert/2001-unconditional.png).

| Trial | red circle left | red circle center | green circle left | green circle center | green circle right | blue circle right |
|---|---|---|---|---|---|---|
| Target 2001 | <img src="screenshots/imaging/transfer-bert/2001-0-reference.png" alt="red circle left" width="85"> | <img src="screenshots/imaging/transfer-bert/2001-1-reference.png" alt="red circle center" width="85"> | <img src="screenshots/imaging/transfer-bert/2001-3-reference.png" alt="green circle left" width="85"> | <img src="screenshots/imaging/transfer-bert/2001-4-reference.png" alt="green circle center" width="85"> | <img src="screenshots/imaging/transfer-bert/2001-5-reference.png" alt="green circle right" width="85"> | <img src="screenshots/imaging/transfer-bert/2001-8-reference.png" alt="blue circle right" width="85"> |
| 1001 | <img src="screenshots/imaging/transfer-bert/matched-1001-0-generated.png" alt="red circle left" width="85"> | <img src="screenshots/imaging/transfer-bert/matched-1001-1-generated.png" alt="red circle center" width="85"> | <img src="screenshots/imaging/transfer-bert/matched-1001-3-generated.png" alt="green circle left" width="85"> | <img src="screenshots/imaging/transfer-bert/matched-1001-4-generated.png" alt="green circle center" width="85"> | <img src="screenshots/imaging/transfer-bert/matched-1001-5-generated.png" alt="green circle right" width="85"> | <img src="screenshots/imaging/transfer-bert/matched-1001-8-generated.png" alt="blue circle right" width="85"> |
| 2001 | <img src="screenshots/imaging/transfer-bert/fresh-2001-0-generated.png" alt="red circle left" width="85"> | <img src="screenshots/imaging/transfer-bert/fresh-2001-1-generated.png" alt="red circle center" width="85"> | <img src="screenshots/imaging/transfer-bert/fresh-2001-3-generated.png" alt="green circle left" width="85"> | <img src="screenshots/imaging/transfer-bert/fresh-2001-4-generated.png" alt="green circle center" width="85"> | <img src="screenshots/imaging/transfer-bert/fresh-2001-5-generated.png" alt="green circle right" width="85"> | <img src="screenshots/imaging/transfer-bert/fresh-2001-8-generated.png" alt="blue circle right" width="85"> |
| 2001 · reordered | <img src="screenshots/imaging/transfer-bert/reordered-2001-0-generated.png" alt="left red circle" width="85"> | <img src="screenshots/imaging/transfer-bert/reordered-2001-1-generated.png" alt="center red circle" width="85"> | <img src="screenshots/imaging/transfer-bert/reordered-2001-3-generated.png" alt="left green circle" width="85"> | <img src="screenshots/imaging/transfer-bert/reordered-2001-4-generated.png" alt="center green circle" width="85"> | <img src="screenshots/imaging/transfer-bert/reordered-2001-5-generated.png" alt="right green circle" width="85"> | <img src="screenshots/imaging/transfer-bert/reordered-2001-8-generated.png" alt="right blue circle" width="85"> |

This shows limited control by individual words within the familiar sentence structure. Word order matters. Both the tokenization and the encoder changed, and a single run may also reflect different random initialization of the bridge. The experiment cannot isolate tokenization alone or establish a general advantage for BERT. See the [report and protocol](screenshots/imaging/transfer-bert/report.json) and [324 measurements](screenshots/imaging/transfer-bert/measurements.json). To repeat, run `python -B tests/test_imaging_factorization.py` with the same 55-second limit.

### Short GPU checks

The RTX 5070 Ti runs used batch size 2, a 16 × 16 resolution and activation recomputation. DiT and U-Net used a trainable VAE, the built-in Transformer and a Cross-attention bridge. Forge Pixel accumulated gradients over two batches. Each run saved a preview and checkpoint. The checks cover computation and persistence. Too few steps were run to judge quality.

| Generator | Steps | Parameters | Training loss BF16 / FP16 | Peak tensor memory in MiB BF16 / FP16 |
|---|---:|---:|---:|---:|
| Forge Pixel | 4 | 124,160 | 0.22578 / 0.22577 | 34.131 / 34.133 |
| DiT · Flow Matching | 2 | 20,099 | 2.73773 / 2.73678 | 32.488 / 32.490 |
| U-Net · diffusion ε | 2 | 130,903 | 1.43432 / 1.43484 | 34.256 / 34.257 |

[Measurements from six runs](screenshots/imaging/gpu-small.json) come from their final training metrics. [Peak PyTorch tensor memory](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.memory.max_memory_allocated.html) excludes other GPU costs such as the CUDA context and allocator reserves. These figures cannot establish a minimum GPU capacity. Losses across different objectives are not directly comparable.

The CPU [designer tests](../tests/test_imaging_designer.py), [token attention tests](../tests/test_imaging_token_attention.py) and [encoder tests](../tests/test_encoder_bridge.py) also covered both generators with both objectives, VAE training, transfer from a selected step, freezing, partial and full updates, resume and composite exports. External profiles used small local instances.

## What was checked by calculation only

Large model shapes were instantiated on `torch.device("meta")` without allocating storage for the weights. Counts matched the designer. All three examples use 1,024 × 1,024 resolution, a VAE with width 128, three levels, two blocks per level and four latent channels. The text Transformer uses width 768, 12 blocks, 12 heads and context 512. The time-query bridge uses width 64 and a 4 × 4 grid. DiT uses patch size 2, 4× MLP expansion and 4,096 tokens. U-Net uses four levels with three blocks per level.

Estimates below are in GiB for full AdamW FP32 training with batch 1 and activation recomputation. The first two memory columns apply to a single GPU run. The next is for a CPU-only run.

| Configuration | Parameters | VRAM | RAM with GPU | RAM on CPU | Disk |
|---|---:|---:|---:|---:|---:|
| U-Net, width 192, 16 heads | 625,949,583 | 31.631 | 21.641 | 52.772 | 23.393 |
| DiT, width 1,152, 28 blocks, 16 heads | 797,642,075 | 35.497 | 27.397 | 62.394 | 29.789 |
| DiT, width 1,536, 28 blocks, 24 heads | 1,322,245,595 | 45.597 | 44.986 | 90.083 | 49.332 |

A single checkpoint for the largest example is estimated at 14.779 GiB. Without recomputation, estimates rise to 171.713 GiB VRAM plus 44.986 GiB RAM on GPU, or 216.199 GiB RAM on CPU. This calculation assumes 64 records, 180 steps, a preview every 30 steps and no additional intermediate version. Add the configured disk reserve, dataset and export space. It accounts for a fallback to full attention matrices. Actual peaks depend on kernels, fragmentation, hardware and libraries.

**None of the three large models was trained.** Speed, memory and quality at these sizes remain unmeasured. On a machine with 32 GB RAM and 16 GB VRAM, the large run was blocked before weight allocation. The worker uses one device with no multi-GPU distribution or optimizer offload. Integer ranges, image limits and a metadata budget of 131,072 parameter tensors apply. Disk throughput, hash checks and copying optimizer states can also limit scale. On a home PC, begin with a lesson, a 16–32 grid, a few trial updates or a bridge-only run on a small model.
