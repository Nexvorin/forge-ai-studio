# Frequently asked questions

[Русский](FAQ.md) · [First project](QUICKSTART.en.md) · [Troubleshooting](TROUBLESHOOTING.en.md) · [All guides](../GUIDE.md#english)

### Which file do I download? How do I open Studio later?

Download the [Windows x64 installer](https://github.com/Nexvorin/forge-ai-studio/releases/download/v0.3.0/Forge-AI-Studio-0.3.0-windows-x64.exe) and [verify SHA-256](INSTALL.en.md). Open **Forge AI Studio.exe** in the installed folder. The default path is `%LOCALAPPDATA%\Programs\Forge AI Studio 0.3.0`. Paste it into the File Explorer address bar. Setup creates no shortcuts. The source ZIP is optional.

### Do I need an account, Python or a cloud service?

The lessons need no account. Studio includes its own Python. Setup fetches six verified archives unless you provide the originals beside the installer. Once installed, the included lessons work offline. Searching online catalogs, downloading data or using external servers are separate actions. See [privacy](../PRIVACY.en.md).

### Windows warns about an unknown publisher. What should I do?

The installer and application are unsigned. Confirm the repository, release tag and entire SHA-256 against a trusted source. Stop if uncertain. Keep SmartScreen, antivirus and firewall protections enabled.

### Why can I see my graphics card but only train on CPU?

Studio can read sensors without CUDA support. [Add the CUDA runtime](GPU.en.md), test FP32 and select the card for the job. Setup leaves system Python and GPU drivers unchanged.

### Where is the optimizer setting?

In recognition and image generation, select **Pro** on the settings step. More fields appear, including AdamW and SGD. For language projects the mode opens additional tools. Select **Basic** for the shorter view. Check the values you set in Pro before starting a job.

### How do I add my own examples?

For classification, use one folder per class. For text-conditioned image generation, put a UTF-8 caption named `lake.txt` beside `lake.png`. For chat, prepare question and answer pairs in a supported format. See [formats and limits](FORMATS.en.md).

### Can I start with images alone and attach text later?

Yes, with a compatible U-Net or DiT. Save the unconditional version, attach a supported [encoder](ENCODERS.en.md), choose paired images and captions and start by training only the bridge. A small training set is unlikely to teach general prompt understanding.

### Why did a model with a perfect lesson score miss my photo?

The default test split contains four photos. For a meaningful estimate, collect a separate set covering the lighting, subjects and viewpoints you expect to encounter. The [vision guide](VISION.en.md) explains metrics and how to keep splits independent.

### Can I stop training or return to 0.2.0?

Pause and wait for a [checkpoint](CHECKPOINTS.en.md). Back up your library before upgrading. Choose a separate folder for [migration](MIGRATION.en.md). For rollback, use the original library with the old application. Run `Uninstall.exe` in the installation folder to remove Studio.

### Can I use the app at work?

The [current terms](../LICENSE.txt) allow free use of the application, including commercial work. Source code, third-party libraries, data and models have separate terms. Check the [notices](../THIRD_PARTY_NOTICES.md).
