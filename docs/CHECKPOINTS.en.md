# Language model checkpoints

[Русский](CHECKPOINTS.md)

## Resume a run

Open a paused training run and resume it. Forge checks the checkpoint, settings, original data versions and tokenizer. Keep the same settings and access to the original data for exact continuation. To change either, start a new run from the saved weights. The new run starts with fresh counters and optimizer state.

- **Latest** follows `last.json`. If the checksum or header fails verification, Forge looks for an earlier valid version.
- **Best** follows `best.json` and validation loss. A best version requires a recorded validation score.
- **A specific step** opens exactly the chosen directory. A failed check will never silently switch to a different step.

If the optimizer cannot be restored, try an earlier checkpoint or export the intact weights and start a fine-tuning branch. Generation and ordinary weight export skip the optimizer file. Use a copy of the library for recovery.

## Which versions stay on disk

The retention setting controls how many recent checkpoints a run keeps. After writing a new checkpoint, Forge may remove older automatic saves. Even a setting of 1 keeps the two latest versions when available. Forge also protects the best checkpoint, manual saves and a verified earlier recovery point. If it cannot verify a recovery point, it keeps the entire history.

Before removing an automatic save, Forge reads its files again, checks their hashes and verifies the directory contents. It keeps versions with extra files, links, an unclear manual-save flag, a directory that changes during verification or a failed check. Large checkpoints take longer to verify. Protected versions can raise disk usage above the selected limit.

Automatic cleanup preserves manual saves. Deleting the entire model in **Storage** after reviewing the file list and confirming the operation also removes its manual checkpoints. Keep an independent copy of the library if you need these versions later.

## Upgrading from 0.2.0

Keep `trainer.pt` in the copied library. Forge 0.3.0 checks this file on resume. The next checkpoint uses the new format automatically. Automatic retention still applies in the working directory. Keep an independent backup for long-term storage. Version 0.2.0 cannot resume the new checkpoints.

| File | Purpose |
| --- | --- |
| `manifest.json`, `manifest.sha256` | Configuration, counters, sources, metrics and checksums for the files and manifest |
| `model.safetensors` | Model weights |
| `adapter.safetensors` | LoRA parameters when stored separately |
| `tokenizer/` | Tokenizer files and metadata |
| `trainer.safetensors` | State for resuming a new run |
| `trainer.pt` | Read-only compatibility with older runs |

The bundle format remains `forge-v1`. A resumable checkpoint declares exactly one training state file. A manifest that lists both formats is rejected. Weights-only exports contain neither file. New checkpoints are written and verified in a temporary sibling directory. The directory is then published under a unique name before the pointer changes.

## What is saved

One [Safetensors file](https://github.com/huggingface/safetensors#format) stores `F32` and `U8` tensors. The metadata fields `format = forge-trainer-v1` and `tree` describe the training state. Typed JSON distinguishes dictionaries with integer keys, lists, tuples and tensor references. Decimal numbers preserve Python float precision, including the sign of zero. PCG64 uses integer fields up to 128 bits. The `unevaluated` marker represents the lack of a best validation loss before the first evaluation.

A full checkpoint stores AdamW moments or SGD momentum, parameter groups, scheduler, gradient scaler, random generators, per-dataset sampling positions and training counters. Forge checks dimensions, parameter order, settings and counters. A model on the `meta` device supplies exact parameter shapes without allocating space for weights. Resumed optimizers receive their own copies of the tensors so Windows can release old checkpoint files during rotation.

## Compatibility limits

Forge recognizes a narrow subset of the [PyTorch ZIP format](https://docs.pytorch.org/docs/stable/notes/serialization.html#serialized-file-format-for-torch-save). Supported files use an uncompressed ZIP or ZIP64 archive, archive version 3, little-endian byte order and protocol 2 for `data.pkl`. A data reader maps recognized records to tensor descriptions. It never resolves class names through Python or invokes functions from the file. The application uses neither `torch.load` nor pickle deserialization.

- Before allocating tensors, the reader checks the file size, central directory, names, local headers, references, types, shapes, strides and byte counts. It verifies record CRCs while reading the data. Nothing is extracted to disk. The limits address [archive processing risks](https://docs.python.org/3/library/zipfile.html#decompression-pitfalls).
- Training state is limited to 8 bytes per trainable parameter for AdamW or 4 for SGD, plus 32 MiB. Both the state header and `data.pkl` have individual 8 MiB limits. An archive can contain up to 32,768 entries. Independent contiguous tensors of rank 0 to 2 with zero storage offset are supported.
- For MyAI, choose `best.pt` or `last.pt` beside `ru.model`. The supported export has 69,827,840 parameters in 100 tensors, packed QKV projections and the `net`, `step`, `wiki` and `chat` fields. File size must be between 130 and 300 million bytes. MyAI optimizer state is excluded. The unknown historical token count remains unset.
- An explicit PyTorch export writes `model.pt` as a weights dictionary and reads it back through the same restricted parser. Forge compares logits for three probe sequences. Use Safetensors for regular exchange with Forge.
- Unknown structures, inconsistent dimensions, shared storages and arbitrary classes are rejected. Checksums help detect corruption. Verify the source and authorship of external models separately.

## Verification

On synthetic CPU data, resuming `trainer.pt` at steps 0 and 2 reached the same final weights as uninterrupted training. Tests covered AdamW, SGD, sampling continuity, malformed inputs and FP32, BF16 and FP16 PyTorch exports. MyAI checks covered the full shape layout on `meta` and identical logits on a reduced 12-layer network. No personal weights or vocabularies were used.

An [end-to-end library migration test](../tests/compat/verify_030.py) used a synthetic library created by 0.2.0. Training in the copy resumed at step 3 and completed at step 8 with 512 total tokens. A repeated export passed verification. File hashes and modification times of the source library remained unchanged. These tests do not cover every third-party PyTorch archive, physical GPUs or external model quality.
