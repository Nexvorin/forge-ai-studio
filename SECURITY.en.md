# Forge AI Studio security

[Русский](SECURITY.md) · [Guide](README.md)

This policy covers the Windows x64 desktop build of 0.3.0 Reforge. The [security review](docs/SECURITY-REVIEW.en.md) identifies the tested build, scope and residual risks. Import compatibility with 0.2.0 does not imply that earlier binaries contain these fixes.

## Reporting an issue

1. Pause the affected job. If exposure is possible, stop sharing data with the affected source. Keep only the necessary evidence locally.
2. Open [Security](https://github.com/Nexvorin/forge-ai-studio/security) and look for **Report a vulnerability**. If available, use the [private GitHub report](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately). Otherwise request a confidential channel via [Issues](https://github.com/Nexvorin/forge-ai-studio/issues), for example “Could the maintainer provide a private security contact?” Keep all details and attachments private until a confidential channel has been confirmed.
3. Include the version, installation type, OS, module, expected and actual behaviour, impact and minimal steps using invented data. For distribution problems, include the filename and SHA-256. Remove usernames, full paths, keys, private screenshots, databases and complete logs.
4. Revoke or rotate any publicly exposed secret at its provider. Editing a message cannot invalidate copies of a key.

No public channel for sensitive attachments or response time is guaranteed. For a third-party package issue, also follow the publisher's reporting procedure.

## Safe operation

- **Distribution.** The installer and app are unsigned. Establish the origin of the SHA-256 list separately from the downloaded files. Install to a new local directory without elevation. Leave Windows protection enabled. [Installation](docs/INSTALL.en.md).
- **Models.** Use supported profiles and `safetensors`. Do not execute scripts from model repositories or files. Matching digests establish file identity, without verifying rights, quality or output safety.
- **Files.** Import individual datasets. Only migrate your own trusted library. Keep an independent backup, leave the tree untouched during migration and avoid locations writable by untrusted accounts. [Rollback](docs/MIGRATION.en.md).
- **Network.** The internal service needs only loopback. Keep port forwarding off. If you connect a separate local inference server, verify its origin and data handling. Keep keys out of URLs and search terms.
- **Personal data.** Filters and redaction can miss details. Keep secrets out of training data, object names, captions and prompts. Inspect exports before sharing them. [Data controls](PRIVACY.en.md).

## Maintainers

Refresh dependency advisories and review the exact deliverables for each new release. Check the [inventory and licences](docs/COMPONENTS-0.3.0.csv), corrupted package handling, recovery and preservation of user files during uninstall. [Review sources and distribution separately](docs/BUILD.en.md). A full development environment has different modules from the shipped runtime. Recheck correspondence after changing any build input. Keep build directories and test profiles private.
