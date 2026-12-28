# Enable NVIDIA CUDA and switch back to CPU

[Русский](GPU.md) · [Installation](INSTALL.en.md) · [Hardware](HARDWARE.en.md) · [Troubleshooting](TROUBLESHOOTING.en.md)

## The card is visible but training runs on CPU

NVML can report memory, temperature and utilization even when the active PyTorch runtime only supports the CPU. The standard installation includes that CPU build. After adding CUDA, some jobs still default to CPU. Check the **Device** selection for the individual run.

## Add the optional runtime

1. Save your work, finish all jobs and close Studio. Check free space and driver compatibility with CUDA 13.2. Setup leaves drivers and system Python alone.
2. Reopen **the exact installer used for this copy**. Select **NVIDIA CUDA 13.2**. Choose a new folder for a fresh install. To add CUDA to an existing installation, select the folder containing `Forge AI Studio.exe` and confirm. If the builds differ, install the new one alongside the existing copy.
3. Setup verifies 15 additional upstream archives from PyTorch and PyPI, including PyTorch 2.16.0+cu132 and cuDNN. The download is **2,257,159,962 bytes**. Allow **10 GiB** of additional free space during setup. In the test installation, added file sizes totaled about 3.01 GiB.
4. Wait for verification to finish and open `Forge AI Studio.exe`. The first launch may take longer while Studio verifies the added libraries.

[Archive names, URLs and SHA-256](../desktop/cuda.json) · [NVIDIA terms](https://docs.nvidia.com/cuda/eula/) · [cuDNN terms](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html)

For offline setup, prepare the original archives in `Forge-Packages` beside the installer. See the [offline instructions](INSTALL.en.md#offline-installation) for the `/OFFLINE` command. The `runtime-cuda` folder depends on the corresponding installation.

## Check actual execution

1. From Home open **Hardware** and select **Test GPU**. The device help button explains how to set up CUDA and choose a device.
2. Wait for FP32 to pass. The check also tries FP16 and BF16 with a small operation and gradient calculation. If the card is busy, wait for the other tasks to finish and sensor readings to refresh. Keep memory and temperature protections enabled.
3. Prepare the **Recognize cats and dogs** lesson, select the NVIDIA card under **Device**, and run a short training job. Check the job device and GPU memory. Larger models may need more memory than the test.

## Switch back to CPU

Wait for the current job to save. Choose **CPU** for the next run. Check **Settings → Resources** as well. You can leave the CUDA files installed. When CUDA is unavailable on launch, Studio attempts to start the CPU runtime with a warning. A damaged base installation needs a fresh install in a new folder.

## What was tested

One isolated installation on an RTX 5070 Ti passed FP32, FP16 and BF16 checks and trained a small network from scratch in BF16. With 34 training photos and 100 steps, the best validation result was 6/10. After restart the test result was 3/4 on both GPU and CPU. Automatic fallback with CUDA unavailable was verified separately. See [installation evidence and build differences](INSTALLER-AUDIT.md). Multi-GPU systems and sustained large training runs were not tested.
