# Hardware compatibility

[Русский](HARDWARE.md) · [Enable CUDA or switch back to CPU](GPU.en.md)

Open **Settings → Hardware**. Finish or pause active jobs. Choose **Test CPU**. For NVIDIA systems with multiple cards, select the GPU at the top of the page and choose **Test GPU**.

This on-demand check runs in a separate process with a 30-second budget. It leaves installed components, drivers, system settings, voltages, clock speeds and fan controls unchanged. No model weights, datasets or network connection are required.

## Reading the results

| Information | Source | Interpretation |
| --- | --- | --- |
| CPU, core and thread counts, free RAM, disks | OS interfaces and psutil | Compare available memory with the estimate for your task. |
| GPU model, driver, Compute Capability, VRAM, load, temperature and power | Available [NVIDIA NVML readings](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) | Identify busy cards. Missing sensor data is reported as unavailable. |
| Compiled CUDA version and architecture | Installed PyTorch build | Useful for diagnosing compatibility. The GPU check independently tests execution. |
| FP32, FP16, BF16 | Real 32 × 32 matrix multiplication and backward pass, checking the result, gradient and dtype | Success confirms these operations. Run a small experiment with your model for memory and performance estimates. |
| Check duration | Elapsed time including startup and library loading | For training performance, compare steps or tokens per second within an experiment. |
| Peak tensor memory | [PyTorch counter](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.memory.max_memory_allocated.html) | Total VRAM use can be higher because of the CUDA context, driver and other applications. |
| Recommended precision | Selection rule based on the operations and PyTorch capabilities | A starting point. Existing training settings stay unchanged. |

Studio selects FP32 on the CPU. Other types may run in software. A GPU must pass FP32. BF16 is preferred when the operation passes and [PyTorch reports support without emulation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html). Otherwise Studio prefers a successful FP16 check, followed by FP32. Actual training options depend on the model engine.

## Readings during training

In Hardware, switch between the utilization, memory and temperature charts. The service samples the system roughly every two seconds. You can inspect intervals from five minutes to one day. For longer intervals the chart retains the most recent sample in each time bucket, so short spikes may be missed.

- **System.** [psutil](https://psutil.io/faq/) measures utilization across all logical processors over an interval. A percentage requires two samples. Used RAM equals total memory minus available memory. Peak RAM covers the current lifetime of the service.
- **Job.** On the training page choose **CPU utilization**, **System RAM** or **Process RAM**. Process RAM includes the resident memory of the worker and its children. Shared pages may be counted more than once. The worker table scales CPU percentages to all logical processors.
- **Graphics card.** CUDA runs show overall memory usage, utilization and temperature on the selected card. Peak process VRAM measures PyTorch tensor allocations. A CPU job displays **Not used** for the GPU even if the system chart shows activity from other applications. Unavailable sensors have no reading. This included CPU temperature on the tested machine.

Job sensors refresh about once per second, so several steps may show the same reading. In Pro mode the final memory and utilization readings correspond to the last step on the chart. If power data is available, energy accounting also includes the time spent finishing the job.

## Troubleshooting

1. **The sensors work, but only CPU training is available.** Check the installed environment. A CPU-only PyTorch build still allows NVML readings. Use the supported Studio CUDA component if needed.
2. **A GPU is hidden or its number changed.** [CUDA visibility and device order](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/05-appendices/environment-variables.html) can differ from sensor numbers. Workers use PCI ordering and respect the visibility mask. An empty mask or `-1` disables CUDA. Numeric indices and unique UUID prefixes can change the order. The page shows the NVML index and logical CUDA number. Ambiguous mappings, incomplete inventory and MIG partitions block the GPU check.
3. **The GPU is busy.** Wait for existing computations to finish. The check leaves other processes alone. Three samples must confirm available resources and temperature. It requires 2 GiB free RAM and, for CUDA, 1 GiB free VRAM. A GPU utilization of 20% or the lower profile threshold blocks startup. The check also requires a temperature below 60 °C. Stricter user or thermal slowdown limits still apply.
4. **An operation or driver failed.** Check the driver, PyTorch build and card details. Automatic precision selection requires the FP32 baseline. When memory is limited, try a CPU, a smaller model or batch, or gradient accumulation.

Only the selected visible GPU is passed to the subprocess. It verifies the GPU identity before computing. The [PyTorch allocator](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.memory.set_per_process_memory_fraction.html) is limited to 256 MiB during this test. The CUDA context requires additional memory. The parent checks the sensors roughly every 250 ms. Missing telemetry, another compute client, thermal throttling, a temperature of 70 °C or insufficient memory stop the check. These thresholds apply to this short experiment. Consult the manufacturer for hardware ratings.

## Verification

Studio uses available operating system memory for resource checks. The sum of installed memory modules can be higher.

In the [CPU test](../tests/ui/text-stability.mjs) a compact language model ran for 256 steps on one thread with a context of 128 and a batch size of 2. On the final step the chart and readings panel showed 32.2% system CPU utilization and 571.5 MiB of process RAM. One system sample reported 18% GPU utilization, 1,794.8 MiB of VRAM in use and 50 °C via NVML. The CPU job displayed **Not used** for the GPU because it performed no CUDA computations.

![Final readings and chart in Pro mode, shown in Russian](screenshots/language/cpu.png)

An isolated development build used PyTorch 2.16.0+cu132 on one RTX 5070 Ti with CUDA 13.2. NVML and PyTorch agreed on compute capability 12.0. Results for the installed CUDA runtime are [reported separately](GPU.en.md).

| Check | FP32 | FP16 | BF16 | Total time | Recommendation |
| --- | --- | --- | --- | --- | --- |
| CPU | Passed | Passed | Passed | 1.734 s | FP32 |
| RTX 5070 Ti | Passed | Passed | Passed | 18.453 s | BF16 |

The first GPU attempt stopped when the occupancy guard detected the additional interpreter process launched by the Windows virtual environment. The updated guard recognizes only the owned process and a verified child interpreter with matching arguments. The completed run reached 33,580,032 bytes of peak GPU tensor allocations. The temperature was 41 °C before and after the check. No compute processes were active on either reading. Large models, sustained loads and physical multi-GPU systems were outside this test.

[Diagnostic tests](../tests/test_device_probe.py) cover visibility, remapping, busy devices, lost sensors, insufficient memory and timeouts with synthetic readings. The real CPU worker test disables CUDA within its own test environment.
