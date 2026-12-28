# Security review of 0.3.0 Reforge

[Русский](SECURITY-REVIEW.md) · [Guide](../README.md)

28 December 2026, Windows x64, `release` profile. See [SECURITY.md](../SECURITY.en.md) for private reporting and the [privacy notice](../PRIVACY.en.md) for retention.

**Scope.** The unsigned Windows installer has SHA-256 `cbce8db975df86ca0db09da5faff1ceb32e60a77eec5d1f4c229b85f8fe99ae2`. The installed CPU inventory covered 11,106 files. No confirmed disclosure or high-severity issue affecting the shipped paths was identified in these checks. This is a scoped review, with the remaining risks listed below.

## Changes and checks since 0.2.0

| Boundary | Handling in Reforge | Evidence |
| --- | --- | --- |
| Window and service | Random port on `127.0.0.1` only. Per-session key sent over a private child-process pipe. Validation of Host and any supplied Origin. Actions require a key. The `/health` endpoint returns status fields including a separate nonce. | [Service](../forge/server.py) · [Installed runtime](../tests/compat/installed_030.py) returned 401 without a key and 403 with the wrong Host or null Origin. |
| Electron | Sandbox, context isolation, no Node in the page. Dedicated IPC with sender and argument validation. External navigation and requests blocked. CSP restricts scripts to the local origin and blocks framing and external objects. The startup protocol exposes a fixed set of resources. | [Main process](../desktop/main.cjs) · [Window checks](../tests/desktop.mjs). No session key in the window URL, sessionStorage or state file. |
| Camera | Foreground confirmation and a short authorisation window for local video. No microphone. Leaving the page releases the stream. | [Synthetic video](../tests/ui/vision.mjs). No physical device was activated. |
| Import, saving and migration | Checks on local paths, overlap, Windows junctions, links, device names, file types, sizes and counts. Copies to a separate destination with content verification. Temporary-file writes and confirmation of data actions. | [Paths](../forge/paths.py) · [Migration](../tests/test_migration.py) · [Local object writes](../tests/test_storage_publish.py) · [Checkpoints](CHECKPOINTS.en.md). |
| Models | Explicit tensor profiles and shapes, safetensors, local tokenizers. Restricted declarative parser for legacy checkpoints. Model imports do not call `torch.load`, execute pickle or trust third-party model code. | [Interchange](../tests/test_ml_interchange.py) · [Encoders](../tests/test_encoder_bridge.py) · [Generator](../tests/test_imaging_roundtrip.py). |
| Web sources | Public HTTPS URLs, standard certificate checks, validated connection addresses and redirects. A trusted reference checksum is required before accepting a file. No browser credentials are passed. | [Client](../forge/data/web.py) · [Downloads](../forge/data/downloads.py) · [52 cases with fixture responses](../tests/test_data_web.py). |
| Child processes | Known executables and argument lists. The old Strata profile cannot launch an arbitrary server. The optional llama.cpp child receives an ephemeral key outside its command line. | [Runners](../forge/runners.py) · [Install checks](../tests/test_installer_runners.py). No real external server ran. |
| Diagnostics | Redaction of addresses, personal paths, service values and secret-like strings. Display filtering for older activity logs. This does not anonymise user text or weights. | [Redaction](../forge/redaction.py) · [30 checks with synthetic input](../tests/test_studio_privacy.py). |
| Limits and ambiguous input | ZIP metadata, member count, decompressed bytes, XML depth and nested image or document processing have resource checks. Local BERT configuration, tensor headers and RAM estimates are checked before model allocation. The API requires a JSON object and rejects duplicate Host, Origin, token or media type headers. | [Archive and BERT tests](../tests/test_data_limits.py) · [Session tests](../tests/test_studio_desktop.py). |

## Separate inventory reviews

1. The [local source review](../desktop/review_sources.py) checks eligible paths, extensions, links, case collisions, file sizes, metadata, three decorative assets and hashes for 48 lesson photographs. The [ignore rules](../.gitignore) cover 37 probes including local media. There are no GitHub Actions workflows in the source snapshot.
2. Git history, commit identities and release contents were reviewed locally with redacted Gitleaks 8.30.1 output and additional pattern checks. Reviewed matches included npm integrity data, a tokenizer digest, a translated UI label and an intentionally invalid test address. Only the distribution snapshot descends from the existing public release. The development history, QA profiles, logs, personal data and trained weights are excluded.
3. [Installed application checks](../desktop/verify_setup.py) cover upstream archives, the installer, executables, Electron profile, Python modules and extracted files. Setup rejected a corrupted and a missing archive with codes 13 and 14. An occupied folder returned 10. Removal preserved three unrelated files.
4. Final assembly binds 340 inputs to the tested release profile. The reviewed source ZIP is checked member by member. The release includes the EXE, two ZIPs, both manifests and an installation guide. [Verify all six hashes](INSTALL.en.md) with SHA256SUMS.

## Remaining risks

- **Provenance.** The executables are unsigned and embedded ASAR header integrity is disabled. Someone with write access could change installed files. Protect the install directory and independently establish the origin of the digest list.
- **Dependencies.** [Documented OSV snapshots](INSTALLER-AUDIT.md) covered 239 npm versions and 90 Python versions. One [Pillow 13.0.0 advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) matched. The affected ImageMath module and native extension are excluded from the installed application. They remain in the full wheel and development environment. [OpenSSL 3.5.10](https://openssl-library.org/news/vulnerabilities-3.5/) has two low-severity advisories for modes unused by the downloader. Optional Wasmtime 51.0.0 is excluded from distribution and lacks later native fixes. Keep untrusted modules disconnected. Refresh advisory data before a later publication.
- **Trust boundaries.** The controls cannot secure a compromised host or prevent access by administrators, same-privilege processes, concurrent changes to the filesystem or forwarding through an independent API. Models can memorise text. Check licences, metadata and results before sharing.
- **Test scope.** Development review on one computer. Full network installation, real webcams and some external runtimes remain unverified. [Test conditions](TESTS.en.md) · [Limits](LIMITS.en.md).
