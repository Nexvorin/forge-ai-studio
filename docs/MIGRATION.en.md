# Moving from 0.2.0 to Reforge

[Русский](MIGRATION.md) · [Installation](INSTALL.en.md) · [Checkpoint formats](CHECKPOINTS.en.md)

Reforge can open a **separate copy** of your 0.2 or 0.3 library. The copy contains the catalog, managed files, history, conversations and job records. Datasets and weights referenced by external paths stay at their original locations. The two libraries do not sync.

## Before you start

1. In the previous version, pause running jobs and active pipelines. Wait for checkpoints and file operations to finish. Close the app normally.
2. Locate the library folder containing `studio.sqlite3`, `models`, `datasets`, `runs` and the other managed folders. A typical Beta installation uses `%LOCALAPPDATA%\ForgeAIStudioBeta\Data\Experiments\ForgeStudio`. If you moved the library, use the location displayed in the previous version.
3. Back up the **entire closed folder** to a separate drive. Back up external dependencies separately. The backup may contain source text, prompts and chat history. Restrict access to it.
4. Install Reforge in a separate folder. Open it and pause any active jobs and pipelines. Keep other processes from opening the same library during this operation.

## Create and verify a copy

1. Go to **Settings → Storage → Import library**. Select the previous library folder. Use your own trusted library. For external models and datasets, use the individual supported import formats.
2. Confirm the destination. Enter a new name such as `ForgeStudio-Reforge` in an existing local directory, outside the source, current library and application service folders. NTFS is recommended for timestamp precision. Network paths and directories with links are rejected.
3. Choose **Check space and dependencies**. Review the file count, size, free space, items and jobs. The calculation includes the disk reserve and space for database verification. Read any warnings about unmanaged files. Repeat this step after changing a path or the source contents.
4. To switch, keep the option to open the copy enabled, confirm the verified path and choose **Copy and open**. For a backup only, clear that option and choose **Save copy**. Leave the folders unchanged while Studio copies them.
5. Wait for SHA-256 verification and the completion message. Check the current library path, open projects, a model, sample records and training history. Restart to confirm that the selected copy reopens. Imported queued jobs are paused. Check their paths, device and memory budget before resuming manually.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| A SQLite journal is present | Reopen the original library with the previous version and close the app normally. Keep `-wal`, `-shm` and `-journal` files with the database. Never delete them by hand. |
| Destination exists, overlaps or lacks space | Choose a new name in a separate local folder. Check the disk reserve and repeat the preview. |
| Incomplete import or missing reference | Check external paths and finish the operation in the previous version. |
| Schema mismatch, database damage or checksum mismatch | Stop writes to the folder and use a verified backup. The importer accepts the stock SQLite schema at user version 4. Do not edit the schema number or hashes by hand. |
| Legacy checkpoint rejected | Verify all files and consult the [format restrictions](CHECKPOINTS.en.md). Never run scripts included with a model. |

## Roll back

**To the last library in Reforge.** Pause jobs and pipelines. Open **Settings → Storage → Switch back**, confirm the path and choose **Open library**. If queued jobs remain there, dispatch pauses. Both copies are retained. The control switches between the two most recent Reforge locations.

**To the previous app.** Export any new results separately. Pause jobs, close Reforge and reopen 0.2.0 with its untouched original library. Keep files already used by Reforge separate from this original. Newly created formats and models may be incompatible with 0.2.0.

## Scope of verification

A synthetic project created with the 0.2.0 code retained the size, modification time and SHA-256 of all 35 source files. The copy contained four items, five jobs and a two-message conversation. A real CPU training run resumed at step 3 and reached step 8, followed by a verified export. A separate Electron test covered import, restart, reopening a project and switching back. These findings apply to that build and fixture. No personal libraries were used.

See [tests/compat](../tests/compat), [test_migration.py](../tests/test_migration.py) and [migration.mjs](../tests/ui/migration.mjs).
