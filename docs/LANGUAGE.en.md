# Language models in Forge AI Studio 0.3.0

[Русский](LANGUAGE.md) · [Data guide in Russian](DATA.md) · [Hardware](HARDWARE.en.md) · [Checkpoints](CHECKPOINTS.en.md)

Open **Home → Language models** to train a small network to answer questions or continue text, or to connect a document collection to a chat. A CPU is enough for the first exercise. Both sample datasets are bundled with Studio.

| Goal | Start here |
|---|---|
| Train a model without supplying files | [First experiment](#first-experiment) |
| Use your own questions, answers or prose | [Seven steps](#seven-steps) |
| Edit individual examples or build a vocabulary | [Data and tokenizers](#data-and-tokenizers) |
| Size the model and interpret its chart | [Model builder and training](#model-builder-and-training) |
| Adapt existing weights | [Fine-tuning](#fine-tuning) |
| Add reference documents to a chat | [Chat and retrieval](#chat-and-retrieval) |
| Compare versions or investigate errors | [Testing models](#testing-models) |
| Transfer a skill from another model | [Distillation](#distillation) |
| Move a model to another computer | [Import and export](#import-and-export) |

**Basic** mode shows the most frequently used tools. Select **All tools** to see the rest. In **Pro**, the full set is visible and the create button opens the model builder. Switching modes leaves running training jobs in place. Press **Ctrl+K** for command search, **Ctrl+J** for the queue, **Ctrl+B** to collapse the sidebar and **F1** for help on the current page.

## First experiment

1. Open **Language models → Parcel routing**. Expand the experiment explanation to see the sorting rule. This diagram explains the task. Predictions appear after training.
2. Select **Train on CPU**. Studio prepares conversations, trains a BPE tokenizer and a small Transformer, then writes a report. Training has a 45-second limit. Reading files, starting workers and writing results take additional time.
3. Select **Test in chat** and send the proposed question unchanged. Expand **Test reference** after the first response. Then try rephrasing the question or specifying a city absent from the examples.

![Checking the held-out question about toys for Oslo against its reference answer](screenshots/language/held-out-en.png)

### Two bundled examples

Set the interface language before starting the exercise. The English example uses [routes-en.jsonl](../examples/routes-en.jsonl) and the Russian one uses [routes-ru.jsonl](../examples/routes-ru.jsonl). Each has its own destinations. Return to the sample and start a separate run for the second language. Switching languages keeps your documents and existing weights intact.

| Bin colour | English example | Russian example |
|---|---|---|
| Red | Riga | Рязань |
| Blue | York | Тула |
| Green | Oslo | Самара |
| Yellow | Lisbon | Казань |

The English model answered “green” to “I need to ship toys to Oslo. Which bin should I use?”. In a separate Russian run, the question “Нужно отправить тетради в Самару. Какой ящик выбрать?” received “зелёный”. Both questions came from the held-out test split.

| Measurement | EN | RU |
|---|---:|---:|
| Training / validation / test conversations | 154 / 19 / 19 | 154 / 19 / 19 |
| Actual vocabulary size | 412 | 474 |
| Model parameters | 39,968 | 41,952 |
| Steps / processed tokens | 300 / 18,264 | 300 / 15,653 |
| Tokens contributing to the loss | 2,400 | 2,400 |
| Last training loss | 0.00848 | 0.01458 |
| Last validation loss | 0.00921 | 0.01373 |
| Exact matches on the test split | 19 of 19 | 19 of 19 |

Each desktop run used two CPU threads, FP32, seed 42, two blocks of width 32, a 64-token context and a batch of four whole conversations. The requested vocabulary of 768 exceeded the useful pieces available in these samples. Each test question was evaluated at temperature 0 with a limit of 12 new tokens. The automated test ignores letter case and surrounding whitespace when comparing strings.

This measures four associations on short templates. It provides no evidence of general conversation skills, performance on unfamiliar cities or success on other tasks. On a different machine the time limit may be reached before step 300.

## Seven steps

Use **Basic → Language models → Train on your data**. A copy of either bundled JSONL file is a convenient first input. Then try a small collection of your own with verified answers.

1. **Job.** Use **Answer questions** for question–answer pairs. The model learns from the assistant's replies, including the end of the response. Use **Continue a text** for books, notes or records that follow a pattern. This teaches the model to predict the next token.
2. **Data.** Add files or a folder by dragging them into the drop area, selecting them in a dialog or entering one path per line. Name the project. Choose how to handle possible personal information and secrets. You can mask the match, discard the document or flag the match. Inspect the material yourself because the filter can miss sensitive text. For plain text, choose document, paragraph or line boundaries.
3. **Preview.** Select **Check data**. Compare a few records before and after processing. Questions and replies should appear as separate turns. If they appear as a single string, check column names and roles. The preview is a sample. Confirm the final counts and splits once preparation finishes.
4. **Settings.** Select **Find settings**. Choose a device and a profile. Review the parameter count, vocabulary, context, estimated memory and checkpoint storage. Use the quick profile to test the input format.
5. **Training.** Select **Start training**. Preparing the dataset and vocabulary comes before the first metrics. Watch the step count and validation loss. You can also find the job in the queue.
6. **Validation.** Keep the suggested held-out prompt or enter your own. Select **Test on CPU**. The original prompt lets you compare the response against its reference. Text continuations can have multiple valid answers. In a separate exercise with synthetic weather reports the model reproduced the format but changed a number. Check content, figures and word endings individually.
7. **Export.** Select **Continue to export → Export Forge bundle**. The trained version is already in your library. Export creates a separate portable copy. Wait for load verification.

![Step four with four resource profiles. The user-defined project name stays in its original language](screenshots/language/profiles-en.png)

| Profile | Model target | Vocabulary | Examples per update | Steps | Training limit |
|---|---|---:|---:|---:|---:|
| Quick experiment | tiny | 768 | 4 | 300 | 1 min |
| Save memory | tiny | 512 | 4 | 400 | 3 min |
| Balanced | about 1M or smaller | 4,096 | 8 | 600 | 15 min |
| High quality | about 10M if resources permit | 8,192 | 16 | 1,600 | 60 min |

Profiles are starting points. Layer dimensions and the actual vocabulary determine parameter count. Studio can reduce the network or batch size, accumulate gradients and recompute activations. The memory-saving profile processes one example at a time. The process, libraries and temporary buffers use memory in addition to the tensor estimate. Resources are checked again at launch. A profile name cannot guarantee a particular result on your data.

## Data and tokenizers

### Format the input

For question answering, save UTF-8 text with a `.jsonl` extension. Each line is a separate conversation. CSV columns named `question` and `answer` work too.

```jsonl
{"question":"Which bin is for books going to York?","answer":"blue"}
{"question":"Which bin is for magazines going to Oslo?","answer":"green"}
```

Use messages with roles for multi-turn conversations.

```jsonl
{"messages":[{"role":"user","content":"A parcel for Lisbon."},{"role":"assistant","content":"yellow"},{"role":"user","content":"And one for Riga?"},{"role":"assistant","content":"red"}]}
```

For text continuation, use TXT or JSONL with a `text` field. Two sample lines suffice to test the format. For actual training, collect diverse prompts, replies and phrasings. Reserve independent documents for validation and final testing before tuning. Similar rewrites of a single document in different splits can inflate scores.

### Discovery, cleaning and versions

- **Find data** includes Hugging Face datasets and models, GitHub, Wikipedia, Wikibooks, Wikimedia dumps and direct HTTPS links. External searches require network access. Before downloading, review the licence, size, selected files and available storage. Use **Prepare data** for local sources.
- Inputs include TXT, Markdown, code, HTML, XML, CSV, TSV, JSON, JSONL, Parquet, Arrow IPC, DOCX, EPUB and PDF with a text layer. Scans require text recognition. In **Pro**, configure column mapping, whitespace handling, duplicate removal, filters and split sizes. Preserve meaningful indentation in code.
- In **Datasets**, filter records by text, source or other attributes. Open a record to compare its original and processed text. Choose a vocabulary to inspect question and answer tokens. Edit a message, save a new version and compare it with its parent. Review synthetic data before approval.
- For conversation exchange use JSONL or Parquet. The editor test corrected one reply, exported only the selected dialogue as Parquet and verified that the original file and earlier version stayed intact.

### Vocabulary and source mixtures

**Tokenizers** supports byte-level BPE, BPE, Unigram, WordPiece and SentencePiece BPE. Train the vocabulary on the training split for a new model. Use the original tokenizer when resuming an existing model. Token IDs and special markers matter even when vocabulary sizes are equal.

Try both languages, line breaks, uncommon characters and long numbers. Compare the token count with the model's context. When combining datasets, set source weights to adjust sampling frequency. Zero excludes that source. After editing data, confirm that you selected the new version.

## Model builder and training

In **Pro → Model builder**, select the tokenizer and data. Start small. Presets from tiny to 1B approximate target sizes using the vocabulary. Check the actual parameter count and memory estimate. Large presets can exceed the capacity of a desktop.

| Decision | How to choose |
|---|---|
| Depth, width and FFN | The number of blocks, representation width and hidden feed-forward size affect both compute and weights. Start with tiny when debugging. |
| Attention and KV heads | These control how the model distributes queries, keys and values. Recheck the configuration estimate after adjusting them. |
| Context and attention window | Context limits the combined input and response. Local attention restricts access to past positions. Longer contexts require additional memory. |
| Layers | Available choices include SwiGLU, GELU, GeGLU, RMSNorm, LayerNorm, RoPE and learned positions. Check export requirements before training. |
| Pretraining or SFT | Pretraining uses the text sequence. SFT scores the assistant's replies. Whole-example training skips dialogues that exceed the window. |
| Batch and accumulation | A batch of two accumulated four times gives one update over eight examples. Reduce the batch when memory is tight. |
| Rate and optimiser | Choose AdamW or SGD, a constant, linear or cosine schedule, warmup steps, weight decay and gradient norm clipping. Change one parameter at a time. |
| Device and precision | CPU training uses FP32. Compatible GPUs support FP32, FP16 or BF16. Run [hardware diagnostics](HARDWARE.en.md) first. |

Use the short benchmark before a large run. Set validation and checkpoint intervals and enter a few prompts for **Model evolution**. Align sampling and checkpoint intervals if you want to generate new responses from those steps later. Step zero may have a recorded example without available weights.

Training finishes when it reaches the first active limit for steps, time, tokens, epochs, target validation loss or checks without improvement. Zero disables an optional limit. Resource protection separately uses memory, disk and available GPU sensor thresholds.

### Read the charts

A **step** updates the weights after gradient accumulation. An **epoch** tracks progress through the data. **Training loss** comes from examples used to fit the model. **Validation loss** is measured periodically on a separate split. If training loss falls while validation loss rises consistently, compare an earlier checkpoint. Keep the final test split separate until you have chosen your settings.

Perplexity is derived from token prediction loss. Compare it with the same tokenizer and scoring approach. With SFT, processed tokens include the question context, while supervised tokens identify positions used to compute the loss. Tokens per second and time to first token describe speed. They do not measure correctness.

After requesting a pause or manual save, wait for the job to acknowledge it. Check the step, status and checkpoint before resuming. The [checkpoint guide](CHECKPOINTS.en.md) explains the difference between the full experiment state and portable weights. Start a separate version when switching datasets or objectives.

## Fine-tuning

Choose the base model and checkpoint under **Models → Fine-tuning**. Name the new version and check the tokenizer. Train on all tokens or only the assistant's replies. Full fine-tuning can restrict updates to selected blocks. With **LoRA**, choose projections, rank and adapter scaling. The original matrices stay frozen. **NF4** reduces memory for supported frozen matrices. Other tensors and temporary buffers still require space.

Two versions of the Russian sample began from the same checkpoint and each processed 512 tokens over four steps.

| Version | Trainable parameters | Total | Last training loss |
|---|---:|---:|---:|
| Full SFT | 41,952 | 41,952 | 2.7970 |
| LoRA on replies | 2,048 | 44,000 | 2.8753 |

Full training changed the weights' checksum. LoRA preserved the base checksum and wrote the changes to the adapter. Four steps verify the update method. A longer comparison is needed to choose a model. A separate run covered eight LoRA steps with NF4 and verified adapter export.

## Chat and retrieval

**Ctrl+N** starts a chat. Choose the model version and checkpoint. Configure the system message, response length and sampling settings. Temperature 0 is useful for repeatable comparisons. Top-K retains a fixed number of candidates, Top-p uses cumulative probability, and Min-p filters candidates relative to the most likely token. Repetition penalties and stop strings are available. Compare the same question with the adapter enabled and disabled.

**Enter** sends the message and **Shift+Enter** inserts a line break. Retrying preserves the previous answer. **Resume** extends a response. Branch the chat to try a different question. Export as Markdown or JSON. Use JSON to preserve structured citation metadata.

### Verify an answer against documents

1. In **Datasets**, select a reviewed version and open **Knowledge base**. Choose a chunk length of 32 to 8,192 characters, overlap up to 80% and any documents to exclude.
2. Choose full-text search for words, vector search for similarity or hybrid search for both. Vectors can use trigrams or a compatible local BERT model. Trigrams favour similar spelling.
3. Create the index and test retrieval. Search for a phrase and open its document. Check that the passage contains the fact you need.
4. Select **Chat with this knowledge base**, ask a question and expand **Sources**. Each link opens the original document. The display includes the record number, character range and text supplied to the model. Compare the answer with the cited passage. A model can misinterpret an accurate quote. Rebuild the index when the underlying version changes.

Retrieval-augmented generation (RAG) attaches relevant passages to the prompt without changing weights. For local decoders, Studio accounts for template tokens, the system message and the complete current question. Chat requests up to five matches, checks text and offsets against the original documents, and includes only excerpts that fit. Short contexts may reduce quotes and response length. Earlier turns remain in the history even when omitted from a prompt. Shorten the question or system message if they exceed the available window on their own. When a local server has no accessible tokenizer, prompt size is estimated in bytes. Continuing an earlier answer does not trigger a new search.

In a 64-token test, one of five hits fit as a complete record about sending books to Ryazan. The full input occupied 56 tokens, leaving eight for the response. Short contexts can lead to repetition or brief answers. In a separate controlled check, changing the reference document changed the same model's answer from “синий [1]” to “красный [1]” for the same question. Both links were verified against the original documents, including after a library move.

## Testing models

- **Arena.** Choose two to eight versions, a common prompt and shared settings. In blind mode, rate responses before revealing names. Inspect content and time to first token.
- **Automatic tests.** Create a suite of up to 500 questions. Enter plain lines or JSON lines with `prompt`, `expected` and `category`. Only questions with a reference contribute to exact match. Check meaning and repetition manually for open-ended text.
- **Lab.** Enter a prefix and run diagnostics. Inspect attention, activations and next-token candidates. Advance by one token to trace continuation IDs.
- **Logits.** Compare two compatible distributions on the same prefix. Change the temperature and observe how probabilities move for the same token IDs.
- **Model evolution.** Choose a control prompt, compare saved samples by step, add a rating and open two available checkpoints in the arena.
- **Experiments.** Compare configurations and charts, show only differences, duplicate a run or export HTML, CSV or JSON. During a parameter sweep, limit the number of runs, steps per run and the total budget.

![Revealed results of a blind comparison between two Russian-language fine-tunes](screenshots/language/comparison-en.png)

In an eight-step sweep on synthetic conversations, learning rate 0.0003 yielded validation loss 6.134. With 0.0012 it was 5.917. This was a short test on one sample. Repeat promising settings on independent runs before applying them to your data.

## Distillation

1. Choose a student and create a teacher profile. Use a library model, a compatible GGUF on CPU or an already running local server with a compatible API. Test connectivity and inspect available capabilities. A successful test response alone does not demonstrate subject knowledge.
2. Name the experiment and define the target skill. In the program, provide questions or materials or request a teacher proposal. A reference line can look like `How many days are in a week? ||| 7`. The reference is used for review. Confirm that you have permission to train on the responses.
3. Start with a small batch. Limit response length, consecutive errors and total budget. In **Review**, inspect answers, omissions, duplicates and overlap with held-out questions. Corrected items go through review again. Investigate empty or truncated replies.
4. For DPO, generate multiple replies to each prompt. Compare alternatives for the same conversation, accept one, reject another and explicitly confirm the pair in **DPO preferences**. After revising decisions, check the pairs and rebuild the cache.
5. Assemble the dataset and copy, then choose a training objective below. For cached objectives, calculate storage first. Save the cache and wait for verification. Select **Train copy**.
6. In the comparison view, rate responses before revealing model identities. In **Weaknesses**, use the same questions before and after training. Reserve final evaluation until tuning is complete.

| Objective | Requirements | What to inspect |
|---|---|---|
| Text responses | Approved conversations. Teacher and student vocabularies may differ | Cross-entropy (CE) on supervised tokens |
| Full distribution | Accessible teacher weights and an identical tokenizer | CE, KL divergence, temperature and weighting |
| Top-K and remaining mass | Same conditions, plus the number of candidates to keep | Probability outside the list. Large remaining mass means detail is lost |
| Confirmed preferences (DPO) | Two branches fitting the context and scores from the original student | Reward margin and preference accuracy |

![Confirmed pair with accepted answer 7 and rejected answer 8, using a Russian test dialogue](screenshots/language/preferences-en.png)

On parcel routing, a small local teacher matched four of four references. On general questions in a separate run, all four replies needed correction. Review the content before training the student.

Three independent four-step runs used two prepared pairs. The Top-K cache with K = 8 contained 320 bytes of data, with remaining mass 0.9802 on the last step. The full distribution required 7,680 bytes and DPO used 512 bytes, excluding metadata. The small Top-K cache lost substantial distribution detail in this exercise.

## Import and export

| Goal | Format |
|---|---|
| Transfer to another Studio installation | **Forge bundle** with Safetensors weights, configuration and tokenizer. Optimiser state stays with the experiment. |
| Use tensors in PyTorch | **PyTorch state dict** with configuration and tokenizer. |
| Compatible Transformers models | Check the architecture and `tokenizer.json`. A custom decoder needs RoPE, SwiGLU, RMSNorm and projections without bias. Merge the adapter. |
| Local inference with llama.cpp | **GGUF** for supported Llama, Qwen2, Qwen3 and compatible Forge models. Export needs a context of at least 64 and ByteLevel BPE. Linked GGUF files support CPU inference. |
| Transfer only LoRA changes | **LoRA adapter**. Keep the exact base version and tokenizer available to the recipient. |

To load a bundle, open **Models → Import** and select its folder. Use the dedicated GGUF link action for a GGUF file. Wait for verification. To transfer an experiment with optimiser state, follow the [library transfer guide in Russian](STORAGE.md). For older MyAI and Forge files, check [compatibility limits](CHECKPOINTS.en.md).

In one INT8 export of a tiny decoder, packed weights occupied 50,620 bytes. The measured compression ratio was 3.32× and relative L2 logit error was 0.00858. The first token matched in all three probe prompts, and reimport passed verification. INT4 may affect output more strongly. Keep original weights and run your own tests after transfer.

## Troubleshooting

| Symptom | Suggested checks |
|---|---|
| The wizard cannot train on replies | Check for a question and non-empty answer, correct roles and column mapping |
| Missing held-out prompt or validation metric | Inspect split sizes after filtering and deduplication |
| Too few supervised tokens | Check conversation length against context, whole-example mode and the SFT mask |
| Empty reply, repetition or incomplete characters | Check tokenizer, template, prompt and answer lengths, data coverage and an earlier checkpoint |
| Search finds material but chat shows no citations | Check window size, system prompt length and whether the index matches this document version |
| Insufficient memory | Reduce the simultaneous batch, sequence length or network size. Check free RAM and VRAM and consider gradient accumulation |
| Two steps cannot be compared | Confirm both checkpoints and the common control prompt are available |
| Teacher logits are unavailable | Check local weight access and tokenizer compatibility. Use text distillation when vocabularies differ |

### Reproducing the checks in a development checkout

With the build and test environment already prepared, run `node tests/ui/text-examples.mjs` from the repository root for both bundled examples in separate libraries. `node tests/ui/text-advanced.mjs` exercises base training, full SFT, LoRA, arena, RAG and logit distillation. In `tests/ui`, `editor.mjs`, `exchange.mjs`, `versions.mjs --nf4`, `research.mjs` and `sweep.mjs` cover editing, exchange, adapters and comparisons. `distillation.mjs` verifies manual corrections. `targets-monitor.mjs` executes `targets.mjs` and checks the metrics of three objectives. All these exercises use CPU and synthetic data. They exclude remote teachers, third-party weights and large models.
