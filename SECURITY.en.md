# Forge AI Studio 0.6.0 security

[Русский](SECURITY.md) · [Verify SHA-256](INSTALL.md#english) · [Data handling](PRIVACY.en.md)

- Use setup from the [official release](https://github.com/Nexvorin/forge-ai-studio/releases/tag/v0.6.0). The installer has no Windows publisher signature. Stop if the SHA-256 differs.
- The `.forge-update` file carries signed release information and the setup hash. To verify inside a compatible Studio, place it next to the executable. Updates are user initiated. The file is optional for first installation.
- Only use trusted weights, scripts and projects. Check plans and outgoing data before using an external client. Keep tokens out of reports and restrict the local API to your own machine.
- To report a vulnerability, open [Security](https://github.com/Nexvorin/forge-ai-studio/security) and choose **Report a vulnerability** if available. Otherwise request a private contact via [Issues](https://github.com/Nexvorin/forge-ai-studio/issues). Include only the affected version and general area. Keep reproduction details and personal files private.
