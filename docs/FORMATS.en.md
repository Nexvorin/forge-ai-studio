# Data and interchange formats

[Русский](FORMATS.md) · [Guide](../README.md)

The file format determines how Studio reads data. Check the source, license, size and model architecture separately. Work from a copy in its own local folder. Never paste an access token into a URL.

## Language

| Input | Preparation |
| --- | --- |
| TXT, Markdown, RST, SRT/VTT subtitles and source code | Start with a small UTF-8 file. Split by paragraph, line or document. Code is read as text. |
| CSV, TSV, JSON, JSONL, NDJSON | Select text or conversation columns. Write one complete object per line in JSONL. |
| Parquet, Arrow, IPC, Feather | Preview columns. Check that the selected rows leave enough examples for training and held-out tests. |
| HTML, XHTML, XML, DOCX, EPUB, PDF | Studio extracts text. Scans without a text layer need OCR first. Password-protected PDFs are unsupported. |
| ZIP, GZ, BZ2 | ZIP limits are 10,000 entries, 2 GiB per file and 8 GiB overall. Use a single text, CSV/TSV, HTML, XML or JSON file in GZ or BZ2. Streaming decompression stops at 32 GiB. Compression ratios above 300 are rejected. |

A question and answer example in JSONL

```json
{"question":"Which route takes parcel 17?","answer":"Blue."}
```

Use varied questions and consistent answers. Reserve different examples for testing. [Language models](LANGUAGE.en.md) · [File readers](../forge/data/extract.py)

## Images

Use JPEG (`.jpg`, `.jpeg`, `.jfif`), PNG, BMP, WebP or static GIF. Each file must fit within 32 MiB, 24 million pixels and 16,384 pixels per side. Studio applies orientation and converts images to RGB. Inspect transparent regions in previews. Duplicate detection uses decoded pixels.

- For classification, place examples in folders such as `photos/cat/01.jpg` and `photos/dog/02.jpg`. Use several different pictures per class. Recognition datasets accept up to 50,000 files.
- For detection and segmentation, use Forge Vision or the supported subsets of COCO JSON, YOLO TXT and indexed PNG. YOLO coordinates range from 0 to 1. Each mask pixel identifies a class. A single mask may lose the boundaries between instances of the same class. See [annotation schemas and limits](VISION.en.md).
- For generation, put `lake.png` and `lake.txt` together. A UTF-8 caption file can contain up to 512 characters within 8 KiB. Edit captions manually or train with images alone. The default generation scan limit of 100,000 images is configurable. See [image generation](IMAGING.en.md).
- To test video, try a local WebM file with a compatible codec. Additional container support depends on the decoder. Audio is disabled and the camera requires explicit permission.

## Models and versions

| Bundle | Requirements |
| --- | --- |
| Forge language model | Safetensors weights, a configuration and a tokenizer. Resuming the optimizer requires a complete [checkpoint](CHECKPOINTS.en.md). |
| Transformers and PyTorch | Only architectures and weight layouts covered by the [language guide](LANGUAGE.en.md) are supported. Model code is never run. GGUF requires a compatible optional CPU component. |
| Forge Vision | Export the model folder with class names and preprocessing settings. ResNet-18 has a separate validated profile. |
| Forge generator | A full model export includes its architecture and required components. A separate LoRA adapter requires the exact base version. Copy the entire folder. |
| Text encoder for a generator | Local CLIPTextModel, BertModel and T5EncoderModel need `config.json`, `model.safetensors` and a compatible tokenizer. For Forge, select a complete trained model. [Compatibility profiles](ENCODERS.en.md) |
| Image captioning | Use a compatible local [BLIP model](CAPTIONS.en.md) with its tokenizer and processor. Save manual edits as a new version. |

For catalogue downloads, supply a trusted reference SHA-256 digest for every selected file whose publisher did not provide one. Renaming a file extension cannot convert its contents.
