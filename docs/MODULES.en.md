# Extending the studio

[Русский](MODULES.md) · [Guide](../README.md)

Three model families ship in 0.3.0. Language jobs use the original handlers in `forge/ml`, `forge/distill` and `forge/data`. Classification, detection and segmentation use `forge/vision`. Image generation runs in `forge/imaging`. See the [test report](TESTS.en.md) for the scope of each check.

## Module contract

1. Pick a unique short key of lower-case Latin letters and digits, starting with a letter. Put the backend under `forge/<key>`. Register the key, jobs and outputs in [MODULES](../forge/modules.py). Assign resumable jobs to `training` and model execution jobs to `inference` so the scheduler can apply resource rules.
2. Handle only known `<key>_action` requests in `action(studio, action, p)`. Keep validation and lightweight estimates here. Defer ML imports to the worker.
3. Return validated parameters and device from `prepare(store, kind, params)`. Reject unknown fields and non-finite numbers. Check identifiers, schemas and file digests. Compare requirements with memory, disk and device budgets before constructing the network. The [planner](../forge/planning.py) checks the selected device as well.
4. Execute `run(ctx)` in a [separate worker](../forge/worker.py). Recheck parameters, file identity and revisions. Use `Progress` to report actual measurements. Handle pause, stop and save at step boundaries. Check the schema and optimizer before resuming. Start a new stage when model composition changes.
5. Outputs of kind `<key>_<output>` map to the `<key>-<output>s` directory. Write to a temporary staging folder inside the library, validate, then publish atomically to a new location. Register the object after verification. Account for a retry if the process exits after publishing it.
6. Add routing and state handling to `frontend/src`, bilingual copy, guided settings, detailed controls and explanations. The registry does not build the UI. Only expose available workflows. Verify the list of supported types when migrating libraries.

The [contract tests](../tests/test_studio_modules.py) add six descriptions to a temporary in-memory registry for speech synthesis, transcription, audio, video, 3D and forecasting. Their jobs and directories stay separate. Tests verify that this creates no live routes and imports no code. The release includes no models for those six tasks. It does not import plugins from user files.

## Minimum verification

Run `tests/test_studio_modules.py`, `tests/test_queue.py` and the family tests in an [isolated build environment](BUILD.en.md). Use a small dataset to check cancellation, resumption, export and reload in another library. Test version mismatches, resource limits and unreadable files. Compare step counts, weights and predictions. Repeat in a package build and in both languages.
