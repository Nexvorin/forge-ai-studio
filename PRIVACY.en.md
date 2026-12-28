# Privacy in Forge AI Studio 0.3.0

[Русский](PRIVACY.md) · [Guide](README.md)

This notice covers the Windows desktop build of Reforge dated 28 December 2026. Local training, built-in lessons and viewing results require no account. Forge has no built-in usage analytics, remote training service or automatic project upload.

## Data on this device

| Default location | Possible contents |
| --- | --- |
| `%LOCALAPPDATA%\ForgeAIStudio\Data\Experiments\ForgeStudio` | Library. Projects, queue records, sources and paths, datasets, annotations, vocabularies, models, checkpoints, conversations, prompts, search indexes, generated results, metrics, reports and logs. |
| `%LOCALAPPDATA%\ForgeAIStudio\Data\Cache\ForgeStudio` | Temporary files, computation caches and the embedded browser engine cache. |
| `%LOCALAPPDATA%\ForgeAIStudio\window` and `service` | Window preferences, language and session housekeeping files. |
| Folders you select | Original imports, exports, backups and separately saved versions. Migrated libraries can use a different path. |

Check your active location under **Settings → Storage**. Forge reads selected files and can scan a selected directory including its subfolders. Prepare an import folder containing only project materials. Forge does not encrypt these files. Protect your Windows account and consider any existing sync settings when choosing a folder.

Diagnostics read CPU, GPU, memory and storage information from the system. Available sensors can report utilisation, temperature and power. Device readings and performance measurements inform recommendations and run history.

## When information leaves a process

- The desktop window connects to its own service on `127.0.0.1`. A private pipe carries the random session key. Local workers receive job inputs.
- If you choose a separate compatible server on the same computer, it receives the prompt, messages and any selected passages for retrieval. Check who operates that server, its logging and forwarding rules. Third-party software can forward data even when its address is local.
- The installer contacts package sources if original archives are missing. See [offline installation](docs/INSTALL.en.md). In Studio, online searches, remote previews and selected downloads contact providers such as Hugging Face, GitHub or Wikimedia. The provider may see the IP address, time, path, search phrase and requested identifier. Keep personal information and keys out of search queries and links.
- Webcam evaluation needs a user action and confirmation. Only video is requested. A temporary process analyses sampled frames locally. This mode does not save them to the library or send them to an external service. Leaving the screen closes the stream. Explicitly imported photos and saved images become normal project files.

## Retention and deletion

1. Locate your originals, library and copies. Stop running jobs before moving them. [Make a verified copy](docs/MIGRATION.en.md).
2. Before exporting, check project names, captions, templates, samples, logs and metadata. Diagnostic redaction leaves your documents and model output untouched. A model may memorise training examples.
3. Use the available library actions with confirmation. Check related versions and external copies separately. Removing an original does not automatically erase its model, index or backups.
4. Uninstallation leaves projects and caches in place. You choose how long to keep them. After closing Studio, manage only folders whose ownership you have verified. Forge cannot guarantee irreversible erasure from a storage device.

If you discover an unexpected network request or data disclosure, stop the affected operation and follow the [security reporting instructions](SECURITY.en.md).
