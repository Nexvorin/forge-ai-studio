# Connecting a text encoder to an image generator

[Русский](ENCODERS.md) · [Image generation guide](IMAGING.en.md) · [Compatibility checks](../tests/test_encoder_bridge.py)

The encoder maps each caption to a sequence of features. A bridge passes these features to a U-Net or DiT. Even with a language-trained encoder, the link between features and images needs training on captioned examples. Start with short, clear captions in a language the encoder understands.

## Build a model

1. Prepare an image dataset with captions or tags. For a new model, select **From scratch** and either U-Net or DiT. For a second stage, open a saved unconditional version and choose **Add text**.
2. In **Text encoder**, select **Local model · CLIP, T5, BERT, Forge**. Choose a library model or click **Connect encoder** and select a local folder. For your own Forge language model, use the library selector.
3. Check the profile, parameter count, context, tokenizer, file sizes and memory estimate. Available space already excludes the reserve. **Verify and add** queues the import. Use **Refresh estimate** if the source files have changed.
4. Choose how to connect the components. **Projection** averages valid tokens. **Cross-attention** selects features with a query based on the generation timestep. **Token-level cross-attention** lets individual image regions attend to the tokens and requires more memory. The encoder and generator can have different widths.
5. For a second stage, start with **Bridge only**. Zero-initialized output projections preserve the generator's original response on attachment. Check trainable parameter counts, RAM and VRAM in the assembly panel. You can unfreeze the encoder, VAE or part of the generator and set individual learning rates.
6. Compare prompts with the same seed after training. Repeat with multiple seeds and separately evaluate combinations withheld from training. To transfer the model, use a full generator export and keep the entire directory.

![A DiT with local BERT, a token-level bridge and a VAE. The 4,368 trainable parameters all belong to the bridge.](screenshots/imaging/tokens.en.png)

## Required files

For CLIP, BERT and T5, select a directory containing `config.json` up to 256 KiB, a single `model.safetensors` and a tokenizer up to 64 MiB. Use the matching tokenizer for these weights. T5 checks for `tokenizer.json`, `spiece.model` and `tokenizer.model` in that order. The first existing candidate must pass validation. Other folder profiles require `tokenizer.json`.

| Profile | `model_type` and supported class | Tokenizer and caption boundaries |
|---|---|---|
| CLIP text tower | `clip_text_model`, `CLIPTextModel` | BPE. The IDs of `<\|startoftext\|>` and `<\|endoftext\|>` must match the configured BOS and EOS. |
| BERT | `bert`, `BertModel`, absolute positions | WordPiece with `[CLS]` and `[SEP]`. The `[PAD]` ID must match `pad_token_id`. An optional pooler is checked and discarded. |
| T5 encoder | `t5`, `T5EncoderModel` | Unigram JSON or a SentencePiece model file. EOS and padding IDs must match the configuration. No BOS is added. Supply one embedding table under `shared.weight` or `encoder.embed_tokens.weight`. |
| Forge language model | A complete library model with its latest saved checkpoint | Native BPE, WordPiece, WordLevel or Unigram JSON, or SentencePiece. EOS and an exact vocabulary size are required. BOS is used when defined. The feature extractor takes hidden states before the vocabulary projection. |

If `architectures` is present and nonempty, it must contain just the corresponding supported class. Weights can be FP32, FP16 or BF16. Values are copied into FP32 parameters on load. Training precision is selected separately.

The Transformers references for [CLIPTextModel](https://huggingface.co/docs/transformers/main/en/model_doc/clip#transformers.CLIPTextModel), [BertModel](https://huggingface.co/docs/transformers/main/en/model_doc/bert#transformers.BertModel) and [T5EncoderModel](https://huggingface.co/docs/transformers/main/en/model_doc/t5#transformers.T5EncoderModel) describe the classes and their outputs. Forge import requires the specific profiles listed above.

The supported profiles exclude complete CLIP models with a vision tower, CLIP projection heads, T5 decoders, BERT with a masked-token prediction head, sharded weights, quantized weights, pickle files, custom loaders and third-party code. For a language LoRA, export a merged model first and use its full library copy. Drafts and inference-only items are unavailable. Adding a text bridge to an already trained unconditional model requires a native Forge U-Net or DiT.

## How captions are processed

CLIP and BERT are limited to the size of their position tables and at most 512 tokens. T5 uses 512. Forge uses the smaller of 512 and the native model context. Boundary tokens count toward this length. Long captions are truncated on the right, retaining the final token. Empty captions still have their boundary tokens. The generation form accepts up to 512 characters. Token and character counts can differ substantially.

The importer checks tokenizer family, ID uniqueness and range, special tokens, and compatibility with the embedding table. JSON supports bounded sequences of normalization and pre-tokenization steps, including standard BERT, Unicode, ByteLevel, Metaspace, whitespace operations and specific CLIP patterns. Arbitrary regular expressions and stochastic BPE dropout are rejected. Upstream post-processing templates, decoders and padding policies are disabled. The importer does not apply additional options from `tokenizer_config.json` or chat templates. Token IDs for a given string can therefore differ from the original application.

Features have shape `[batch, tokens, width]`. A mask of shape `[batch, tokens]` excludes right padding from the bridge. In causal Forge models, later padding cannot affect earlier positions. Check whether different captions contain distinct familiar tokens. If many words become UNK or the differences fall beyond the context limit, the bridge may struggle to tell them apart.

## Checks, memory and portability

- Preview reads the settings and file sizes. During import the worker compares them with the preview, stages a private copy and checks tokenizer and tensors. Only verified assets and generated metadata enter the library. There are no model downloads, account requirements, access tokens or remote services.
- The RAM estimate for a local folder includes FP32 parameters, the source weights file, 384 MiB of overhead and 24 times the tokenizer size for parsing. Disk planning includes the files, 1 MiB for metadata, the configured reserve and 128 MiB of extra headroom. The memory check applies both the RAM limit and a ceiling of 90% of available memory. The entire model receives a separate estimate after encoder selection. Even frozen weights must fit in memory.
- Tensor names, shapes, dtypes and finite values are checked, including any permitted auxiliary tensors. Metadata and SHA-256 fingerprints detect configuration, weight or vocabulary changes. Forge checks the selected version again before training. If a newer checkpoint appears, click **Use latest version** and review the estimate again. A matching fingerprint establishes data identity only. Confirm provenance and license separately.
- A full export contains `manifest.json` with the encoder specification, a single `model.safetensors` and exactly one `tokenizer.json` or `tokenizer.model` in `encoder/`. Importing it through **Connect model** restores the composite model without the original encoder folder. A standalone LoRA requires its matching base version.
- Use only trusted files. The licenses for the encoder, tokenizer and training data govern use and redistribution. Vocabulary and trained weights may contain information from their source materials. Check rights and content before sharing.

## What was tested

[Automated checks](../tests/test_encoder_bridge.py) ran on CPU without downloading weights. The test environment used PyTorch 2.16.0+cu132, Transformers 5.27.1, Safetensors 0.8.0, Tokenizers 0.23.3 and SentencePiece 0.2.3.

On small local CLIP, BERT, T5 and Forge instances, features at valid token positions matched reference implementations exactly given the same input IDs and disabled dropout. Separate tests covered FP16 CLIP and T5 files and a BF16 BERT file, converted to FP32 on load. Forge tests also covered a separate output head, learned positions and a GQA configuration with QK normalization. Each of the four profiles was attached to an unconditional DiT, followed by bridge training with frozen weights, export, reimport and pixel equality checks at the same seed. A T5 encoder using a locally trained SentencePiece vocabulary was also jointly trained with a U-Net and token-level attention.

These checks establish specific format and numerical compatibility. Full-size public checkpoints and their language quality were not evaluated. The [color and shape experiments](IMAGING.en.md) use the built-in byte Transformer. They measure performance on familiar captions separately from transfer to unseen combinations.
