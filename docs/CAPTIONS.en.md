# Offline image captions

[Русский](CAPTIONS.md) · [Computer vision](VISION.en.md)

In Image generation, Forge can caption a collection with a compatible local BLIP model. It processes one image at a time on the CPU. Photos stay on your machine. Supply a model and its matching vocabulary.

## Generate and review captions

1. Open a dataset gallery. Save any pending edits as a version, then click **Auto-caption**.
2. Select your local BLIP image captioning folder. Verify the origin and license of your model. Forge does not download the files.
3. **Only images without captions** preserves existing text. **Replace all captions in the new version** rewrites captions in a copy. Both modes retain tags.
4. Start with 32 tokens and two CPU threads. The permitted ranges are 1–8 threads and 1–64 tokens. Models with shorter context windows have a lower token limit.
5. Click **Create new version**. Watch the queue until the job finishes. The gallery will open the new version and retain your original collection.
6. Select a thumbnail, review the caption and correct it in the editor. Add any tags you need, save a new version and choose the reviewed version for training.

The model and vocabulary determine the caption language. Changing the interface language does not translate captions. Check names, colors, counts and actions for mistakes. A model can describe objects that are absent from the photo.

![Local model selection and caption replacement options](screenshots/vision/caption-en.png)

## Model folder

Forge supports [BlipForConditionalGeneration](https://huggingface.co/docs/transformers/model_doc/blip#transformers.BlipForConditionalGeneration) from the installed Transformers package. Models using other BLIP variants may be incompatible.

| File | Requirements |
| --- | --- |
| `config.json` | `model_type=blip`, `architectures=["BlipForConditionalGeneration"]`, `text_config` and `vision_config`. See the [Salesforce configuration](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/main/config.json) for the expected structure. |
| `model.safetensors` | One [Safetensors file](https://huggingface.co/docs/safetensors/index), up to 1,280 MiB and 310 million parameters. FP16, BF16 and FP32 are supported without quantization. CPU inference uses FP32. |
| `vocab.txt` or `tokenizer.json` | A UTF-8 WordPiece vocabulary. Forge prefers `vocab.txt` in token ID order. Only vocabulary entries and added tokens are read from JSON. The IDs for `[DEC]`, `[SEP]` and `[PAD]` must match the configuration. Forge appends `[DEC]` and `[ENC]` to standard BERT lists that omit the two final control symbols. |
| `preprocessor_config.json` | Optional. Must match the [BLIP input profile](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/main/preprocessor_config.json). Forge resizes RGB images to a square using bicubic interpolation, divides by 255 and normalizes channels. |

The configured square is 16–512 pixels per side, divisible by the patch size, with at most 32 patches per axis. The encoder and decoder use GELU with a hidden size up to 1,024 and up to 16 layers and 16 attention heads per component. The decoder shares weights with its input embeddings. Forge checks tensor names, shapes, types and finite values. Greedy decoding picks the highest scoring next token. No code from the model folder runs. Downloads, dynamic architecture discovery, Pickle, BIN, CKPT, sharded weights, BLIP-2 and VQA are unsupported.

## Troubleshooting

- Use files from one compatible model version. Renaming `pytorch_model.bin` does not convert it. Obtain a trusted Safetensors export.
- Leave room for a dataset copy. Forge checks available RAM and the job memory limit before loading the weights. Runtime grows with the number of images and caption length.
- For an empty result, check the vocabulary and length limit. If every image already has a caption, cancel or choose replacement in a new version.
- Failed or stopped jobs do not add an incomplete dataset to the library.

## Verification

The [automated test](../tests/test_image_captions.py) trains a tiny model with one block per component on two solid squares. After reloading, the captions are `red square` and `blue square`. Tests cover offline operation, replacement, tag preservation, manual correction, input bounds and invalid weights. The [Electron test](../tests/ui/vision.mjs) with `--captions` covers import through manual correction. These synthetic weights only test the pipeline. Caption quality on real photos with full-size user-supplied weights was not measured.
