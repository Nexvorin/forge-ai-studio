# Local models and GGUF components in Forge AI Studio 0.3.0

[Русский](INSTALLER.ru.md) · [Installation and rollback](INSTALL.en.md) · [Component review](INSTALLER-AUDIT.md)

The built-in Forge lessons work without these optional components. To use an external model, connect to a trusted local server you already operate, or use the pinned llama.cpp build for direct GGUF access on Windows x64.

## Existing local server

For a running model, select the local API in Settings. Enter a loopback address such as `http://127.0.0.1:8080/v1` and the loaded model name. The endpoint must support the compatible API without requiring a credential from the interface. Use only a trusted local server and data you can share with it. For Strata, use this method. Legacy Strata profiles cannot launch external programs.

## Set up GGUF in the application

Direct GGUF on CPU requires a separate, explicit llama.cpp setup. This optional workflow is experimental. The external binary and full conversion were not run during 0.3.0 testing.

1. Review the [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/b13743/LICENSE) and LLVM OpenMP notices in the archive. Obtain `llama-b13743-bin-win-cpu-x64.zip` from the [official b13743 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13743). Its size is 27,795,455 bytes and its SHA-256 is `d354478ffd7e390a97d56469e6d039cb6a3f83fee4152f612cd6c8afb0f153cb`.
2. Open **Settings → Local server → GGUF support → CPU generation**. In **Local ZIP file**, select the archive you obtained. Check the source and digest, give permission and choose **Verify and add**. Forge checks and copies the original ZIP. The interface does not download the archive or launch the server when adding it. You can also place the **unextracted** ZIP in `%LOCALAPPDATA%\ForgeAIStudio\Data\Runtimes\llama.cpp`. If you have explicitly configured a different Forge data root, use its `Runtimes\llama.cpp` subfolder. To opt out, finish all jobs and move this ZIP elsewhere.
3. Link a GGUF file under Models and select it for generation. Forge checks the ZIP and allowed files, then creates a temporary tool directory in its cache. Allow at least 128 MiB of free space for the tools and additional memory for the model. Generation uses CPU and a single-use local server. Only use trusted weights.

## Export converter

GGUF export also requires the MIT-licensed [converter source archive](https://codeload.github.com/ggml-org/llama.cpp/zip/4e7481175cbd4759df8bee2f1c1a0073effbebd7). Save it as `llama.cpp-4e7481175cbd4759df8bee2f1c1a0073effbebd7.zip`. Its SHA-256 is `a169787c44a37a9e0a9c0739971ec9ebf83940bdc12589107162e072a9d02556`. In **GGUF support → Export converter**, select this second ZIP, confirm its source and choose **Verify and add**. Forge copies only the verified converter files into local storage. Choose **Check components** to refresh the status.

### Prepare the converter with PowerShell

Place the source ZIP next to the server ZIP in `Runtimes\llama.cpp`. From the installation directory, run

```powershell
& '.\resources\runtime\python.exe' -I -B -X utf8 -m forge.ml.install_gguf --offline
```

Only the pinned archive is accepted. The converter files are checked again before use. Choose GGUF export for a supported model. For unsupported architectures or tokenizers, use Forge or Transformers. If the package URL, size or digest changes, a new release review is required.

## If a check fails

- Verify the source, size and digest. Other versions and standalone executables discovered on the system search path are unsupported.
- If the original GGUF has changed, verify it and link it again. A larger context requires more RAM. Reduce the context or use a smaller model.
- If the external API is unavailable, ensure the selected model is already loaded on your trusted local server. Keep that server off your local network and the internet.
- Direct execution uses a temporary loopback connection with a random key in Forge process memory and the child server's environment. Forge keeps this key out of command-line arguments and files.
