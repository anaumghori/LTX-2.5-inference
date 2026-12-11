# Accelerating LTX-2.5 Video Generation with Distributed Execution and Low-Precision Inference

This repository is an inference engine for LTX-2.5, a diffusion transformer that generates video together with an accompanying audio track from a text prompt, and optionally from a reference image. The primary goal is to make video generation substantially faster while preserving the clarity, coherence, and visual quality of the output. The engine serves clips between three and twenty seconds. By default, generation starts at 512×768 and refines to 1024×1536 before decoding (height × width). LTX-2.5 ships with two diffusion transformer versions in the official checkpoint: a distilled variant (`transformer/`), which is step- and guidance-distilled for fast few-step inference (such as an 8-step schedule without classifier-free guidance), and a full non-distilled variant (`transformer_full/`), which runs a longer multi-step schedule with explicit guidance. Although the distilled transformer can produce clips faster out of the box by using far fewer sampling steps, this engine deliberately uses the full transformer so that our optimizations are built and evaluated on the heavier full-guidance workload without sacrificing the quality and controllability of the non-distilled model.

- **Stage 1 generates the scene and audio.** The full transformer jointly denoises video and audio latents over 30 steps. Each step schedules three guidance passes. One processes the positive and negative prompts together, one reuses intermediate activations to compute spatiotemporal guidance, and one isolates audio from video to measure how much each modality influences the other. That gives 90 scheduled passes. Residual caching can skip part of the computation on eligible steps.
- **Stage 2 refines the video.** A learned upsampler doubles the height and width of the video latents. The engine adds noise at the refinement schedule’s starting level, enables the distilled LoRA adapter, and runs three denoising steps with one conditional pass each. The video decoder receives the refined latents, while the audio decoder and vocoder use the audio latents saved at the end of Stage 1.

The engine targets Blackwell RTX PRO 6000 GPUs. Most generation time is spent in repeated transformer evaluations, so the main optimizations reduce the cost of those evaluations or reuse work across them.

- **Attention kernels.** Video self-attention uses SageAttention’s INT8 query–key and FP8 probability–value kernel to accelerate attention over the video tokens. Masked video-to-text attention uses cuDNN, and the remaining attention paths use PyTorch scaled dot-product attention.
- **Compilation and fused projections.** Compiling transformer blocks reduces dispatch overhead in the denoising loop. Fusing the query, key, and value projections where they share an input computes them in a single matrix multiplication.
- **Residual caching.** Stage 1 measures how much the leading blocks’ output changes between steps. When the change stays within a drift budget, the engine estimates the middle blocks’ contribution from cached residuals, still evaluates the final blocks, and reuses the spatiotemporal and modality guidance deltas from the last full step instead of running those extra passes. Periodic full evaluations refresh the cache.
- **Lower-precision projections.** BF16 provides the reference. FP8 quantizes selected video projections and scales activations per token. NVFP4 SVDQuant uses packed four-bit weights and activations for supported projections, with a rank-32 branch that handles outliers. Calibrated scales and FP8 fallbacks protect sensitive projections and boundary blocks, while FlashInfer kernels execute the four-bit matrix multiplications.
- **Prompt reuse and text encoder placement.** Caching prompt embeddings avoids encoding repeated prompts. Keeping the text encoder on the GPU when memory allows also avoids transferring its weights for each new prompt.

The engine distributes requests across GPUs in two ways.

- Data parallelism places a complete model replica on every GPU and sends independent requests to different replicas, increasing throughput for concurrent work without any GPU-to-GPU communication. 
- Pipeline parallelism instead splits the transformer's block stack across two GPUs on one node, passes activations between them over NCCL, and keeps multiple request lanes in flight so one clip can use the second half while another is still in the first. 

### How NVFP4 SVDQuant Works and What Calibration and Tuning Do

Four-bit values have limited precision. A few unusually large activations can force a layer to use a wider range, leaving less precision for the smaller values. For each selected projection, the engine rescales the input channels and applies the inverse scales to the corresponding weights. These changes cancel out before quantization. SVDQuant then uses singular value decomposition to capture the dominant patterns in the rescaled weights with a rank-32 approximation stored as two small BF16 matrices. The remaining weights are packed into NVFP4. During inference, FlashInfer multiplies four-bit activations by the packed weights and adds the contribution from the higher-precision branch.

- **Calibration limits quantization error.** The calibration script runs representative text-to-video and image-to-video prompts through the BF16 model and samples activations separately during scene generation and refinement. For each projection, it tries different amounts of channel rescaling and activation clipping, then saves the settings that give the lowest squared output error on those samples. This lets the engine account for differences between layers and between the two stages. [Calibration script](scripts/calibrate_nvfp4.py)
- **Tuning selects fast GPU kernels.** The size of a projection changes with the number of video tokens, so the fastest FlashInfer kernel configuration can vary with clip length and resolution. The tuning script benchmarks representative token counts on the RTX PRO 6000, then uses the nearest measured count for the remaining supported shapes. It saves those choices in a cache covering both stages for 3–20 second clips, so the engine can look up a configuration during inference. [Tuning script](scripts/tune_nvfp4.py)

## Benchmark Results

All distributed benchmarks ran on two NVIDIA RTX PRO 6000 Blackwell GPUs (95.0 GB VRAM each, PCIe Gen5 x16, 600 W power limit) with compiled transformer blocks, SageAttention, fused QKV projections, step-level residual caching, and GPU-resident text encoding.

After two concurrent warm-up requests, each configuration completed two timed phases:
- **Single-clip latency:** one 12-second text-to-video (T2V) clip and one 12-second image-to-video (I2V) clip (289 frames each), timed separately.
- **Mixed throughput batch:** six requests submitted together, comprising three T2V and three I2V clips spanning 3 s to 15 s. One request used auto-duration. When a request omits the desired length, the model’s duration head predicts it from the prompt. That clip ran for 3.4 s.

Across both distributed modes, moving from BF16 to FP8 and then NVFP4 SVDQuant steadily reduced generation time and increased throughput, reaching up to **1.43×** higher batch throughput and **1.38×–1.40×** lower single-clip latency relative to BF16. Between the two distributed strategies, **data parallelism** delivered **24%–37% higher batch throughput** at every precision, peaking at **5.95 frames/s** (**117.5 clips/hour**) with NVFP4 SVDQuant, while **pipeline parallelism** achieved the lowest single-clip latency (**85.7 s** for 12-second T2V at NVFP4) and kept VRAM usage substantially lower on the second GPU.

### Baseline Reference and Precision Progression

Before applying the engine optimizations, distributed execution, and quantization evaluated below, the [frozen standalone PyTorch BF16 baseline](https://github.com/anaumghori/LTX-2.5-inference/tree/main/baseline_model), which loads the LTX-2.5-Diffusers checkpoint, generated a 12-second (289-frame) 1024×1536 T2V clip in a median of **293.4 seconds** across six timed runs (**0.99 frames/s**), excluding model loading. Six uninstrumented runs finished in a median of **292.6 seconds**, confirming minimal timing overhead. Denoising accounted for 95% of baseline runtime (**233.1 s** in Stage 1 and **46.4 s** in Stage 2), alongside **7.8 s** for weight offloading/reloading and **4.7 s** for decoding, with peak memory reaching **88.4 GB** allocated (**91.0 GB** reserved) at 100% median GPU utilization against the 600 W limit.

Before decoding, the baseline moves the transformer, text encoder, conditioning connectors, spatial upsampler, and duration head (when present) to CPU memory. Their weights are no longer needed for that clip, and releasing the GPU memory gives the video decoder room for its large allocations. After video and audio decoding, the baseline returns those modules to the GPU for the next request.

Because the baseline ran on a single GPU with a different prompt (a humanoid robot scene) rather than the prompts used in the distributed suite, it is not a direct apples-to-apples comparison and is excluded from all speedup calculations. It serves only as a starting reference point for the unoptimized generation cost (~293 s per 12-second clip). All speedups in the table below compare matched workloads against BF16 within the same parallelism mode.

| Parallelism | Precision | 12 s T2V latency (s) | 12 s I2V latency (s) | Mean latency speedup (vs. BF16) | 6-clip batch time (s) | Batch throughput (frames/s) | Batch speedup (vs. BF16) |
|---|---|---:|---:|---:|---:|---:|---:|
| Data | BF16 | 133.2 | 135.5 | 1.00× | 262.7 | 4.16 | 1.00× |
| Data | FP8 | 110.3 | 105.3 | 1.25× | 217.6 | 5.03 | 1.21× |
| Data | NVFP4 SVDQuant | 96.8 | 96.8 | 1.39× | 183.9 | 5.95 | 1.43× |
| Pipeline | BF16 | 118.5 | 120.2 | 1.00× | 350.2 | 3.12 | 1.00× |
| Pipeline | FP8 | 94.5 | 93.7 | 1.27× | 270.5 | 4.04 | 1.29× |
| Pipeline | NVFP4 SVDQuant | 85.7 | 87.2 | 1.38× | 252.2 | 4.34 | 1.39× |

*Mean latency speedup is the BF16 mean of the T2V and I2V single-clip times divided by the configuration's mean latency within the same parallelism mode. Batch speedup is the BF16 six-clip batch time divided by the listed batch time within the same parallelism mode.*

Even before quantization, the optimized BF16 engine cuts 12-second clip generation to under half the ~293 s single-GPU baseline reference. Quantizing to FP8 delivers a substantial first step in both modes, and moving from FP8 to NVFP4 SVDQuant adds a further **18.4%** batch throughput gain in data parallelism and **7.2%** in pipeline parallelism (**85.6 clips/hour**).

Nearly all precision gains occur inside transformer denoising. On the 12-second data-parallel T2V clip, combined Stage 1 and Stage 2 denoising drops from **125.7 s** at BF16 to **103.0 s** at FP8 and **89.4 s** at NVFP4, while VAE decoding and device-to-host copy remain nearly fixed at **5.8–6.2 s** (plus **1.0–2.3 s** for muxing). Residual caching reused slightly fewer Stage 1 steps at NVFP4 (**10/30** on latency clips and **10.2/30** across the batch) than at BF16 (**12/30** on latency clips and **12.2/30** across the batch), yet faster per-step quantized compute still yielded the shortest runtimes in every test.

### Data Parallelism vs. Pipeline Parallelism

Data parallelism and pipeline parallelism trade single-clip turnaround against multi-request throughput and GPU resource balance.

| Parallelism | Precision | Batch scaling (vs. 1-clip FPS) | Batch vs. Pipeline | Per-GPU throughput (frames/s) | Mean GPU util. (GPU 0 / GPU 1) | Mean power (GPU 0 / GPU 1) | Post-load VRAM (GPU 0 / GPU 1) | Peak batch VRAM (GPU 0 / GPU 1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Data | BF16 | 1.94× | 1.33× | 2.08 | 93.5% / 98.4% | 564 / 593 W | 76.0 / 76.0 GB | 94.9 / 94.9 GB |
| Data | FP8 | 1.88× | 1.24× | 2.51 | 89.9% / 98.2% | 525 / 529 W | 72.1 / 72.1 GB | 94.2 / 94.0 GB |
| Data | NVFP4 SVDQuant | 1.99× | 1.37× | 2.98 | 95.7% / 97.9% | 577 / 580 W | 67.5 / 67.5 GB | 94.9 / 94.0 GB |
| Pipeline | BF16 | 1.29× | 1.00× | 1.56 | 82.0% / 83.2% | 460 / 452 W | 56.1 / 22.4 GB | 89.1 / 51.0 GB |
| Pipeline | FP8 | 1.32× | 1.00× | 2.02 | 80.9% / 82.0% | 458 / 448 W | 53.7 / 21.0 GB | 87.7 / 50.3 GB |
| Pipeline | NVFP4 SVDQuant | 1.30× | 1.00× | 2.17 | 79.7% / 81.9% | 429 / 449 W | 52.1 / 21.1 GB | 92.8 / 63.3 GB |

*All columns reflect the six-clip throughput batch except Post-load VRAM (measured after model loading). Batch scaling is the six-clip aggregate throughput (frames/s) divided by the same configuration's single-clip latency aggregate throughput. Batch vs. Pipeline is the pipeline six-clip batch time divided by the listed configuration's batch time at the same precision.*

Because data-parallel replicas run completely independently, adding a second GPU scales batch throughput nearly linearly, saving **52.9–87.5 s** on the six-clip batch over pipeline parallelism. For an isolated 12-second clip, however, pipeline parallelism was **11.0%–14.3% faster** on T2V and **9.9%–11.3% faster** on I2V, as both GPUs contributed to the request (65%–69% mean utilization each, compared with one active GPU at 97%–99% in data parallelism). That single-clip reduction came almost entirely from Stage 1 denoising, while Stage 2 refinement stayed nearly equal.

The VRAM asymmetry in pipeline parallelism stems from how the model is partitioned across devices: GPU 0 holds the text encoder, connectors, duration head, and transformer blocks 0–26, while GPU 1 holds blocks 27–47, the latent upsampler, and the video VAE encoder for reference images (both GPUs carry the video and audio decoders so either device can decode finished clips). Because the text encoder, connectors, and leading 27 blocks outweigh the trailing half, GPU 1 retains substantial free memory while GPU 0 carries most resident weights and sets the practical memory ceiling.

### Why Data Parallelism Is Preferred Over Pipeline Parallelism

Direct measurements from the six-clip benchmark suite point to three concrete differences during concurrent execution:
- **Inter-GPU activation transfers:** Data parallelism performs zero GPU-to-GPU communication. In pipeline parallelism, every denoising step crosses the PCIe Gen5 x16 link via packed NCCL point-to-point sends. Over each six-clip batch, the front half sent **38.2–39.0 GiB** across **311–323** packed messages (3,744–3,888 logical tensors) to the back half, and the back half returned **1.14 GiB** across **198** messages. NVFP4 transferred slightly more data (**39.0 GiB** vs. **38.2 GiB** in BF16) because residual caching reused slightly fewer steps, pushing more full passes across the split.
- **Lower sustained compute utilization:** As reflected in the resource table above, pipeline parallelism sustained **9 to 16 percentage points** lower GPU utilization and **67 to 148 W** less power draw per GPU than data parallelism during the six-clip batch, indicating that both GPUs spent more time waiting rather than executing compute.
- **Shared pipeline stages and decoding.** Two requests can occupy different pipeline stages at the same time, but both need the same GPUs for successive steps. A request can therefore spend part of its execution time waiting for the next stage. At NVFP4, the 10-second T2V request took **155.4 s** from start to finish inside the pipeline batch, compared with **79.0 s** on an independent replica. Five of the six pipeline requests also waited **3.2–5.6 s** for decoding. Some waits overlap with useful work on another request, so adding them would overstate the batch penalty. The batch finishes when its last clip finishes. With two independent replicas able to denoise and decode in parallel, that happened at **183.9 s**, compared with **252.2 s** for the shared pipeline.

These measurements do not isolate an exact percentage breakdown between transfer overhead, cross-stage waiting, and decode contention, as the factors interact. Taken together, they show that pipeline parallelism's inter-GPU dependencies, lower sustained compute utilization, and front-GPU memory bottleneck limit multi-request scaling, making **data parallelism with NVFP4 SVDQuant** the strongest configuration for concurrent throughput and **pipeline parallelism with NVFP4 SVDQuant** preferable only when minimizing single-clip latency is the primary goal.

### Nsight Systems Profiling Results

NVIDIA Nsight Systems traced two concurrent 12-second text-to-video requests on two RTX PRO 6000 Blackwell GPUs using NVFP4 SVDQuant. After warm-up, it captured Stage 1 steps 8–12, then step 24 through refinement and decoding. The table shows how often both GPUs ran compute kernels at the same time. Each percentage covers the interval from the later GPU's first recorded kernel to the earlier GPU's last, counting any kernel outside the NCCL communication library as compute.

| Capture window | Both GPUs computing, data parallelism | Both GPUs computing, pipeline parallelism |
|---|---:|---:|
| Stage 1 steps 8–12 | 99.6% of 5.85 s | 45.5% of 10.96 s |
| Stage 1 step 24 through decoding | 97.6% of 43.67 s | 69.5% of 51.67 s |

In the first window, the data-parallel replicas ran independently with no recorded NCCL kernels. In the pipeline, one GPU computed while the other ran only NCCL send/receive kernels for **32.5%** of the shared interval. For another **21.8%**, one GPU computed while the other had no kernel running. Communication therefore overlapped useful work, but the two halves spent much less time computing together. This helps explain the throughput advantage in the six-clip benchmark. Adding up send/receive durations would overstate their direct cost because those durations overlap work on the other GPU.

In the later window, the same video attention kernel accounted for **33.6 s** of summed kernel time across the data-parallel GPUs and **33.7 s** across the pipeline GPUs. The pipeline also recorded **11.4 s** across 452 host calls waiting for a GPU to synchronize. Those waits can coincide with GPU work. Decoding showed a separate imbalance. Both pipeline GPUs began decoding video together, but the interval from the first to the last GPU operation for video decoding spanned **4.5 s** on the front GPU and **22.4 s** on the back GPU, compared with **4.9 s** on each independent replica. The longer back-GPU tail extends beyond the shared interval in the table.

## Generated Video Comparisons

For the Architecture Studio scene, the prompt asked for a woman speaking beside a drafting table. Her voice was meant to sound close to the listener. The phrase “Close-microphone female voice” was used in the final sentence of the prompt to describe that sound. A visible microphone was never part of the intended scene.

In the original data parallel comparison, both the BF16 and FP8 clips show a microphone in front of the woman. The same thing occurred with pipeline parallelism. The BF16 and FP8 clips again show a microphone in front of her. The NVFP4 clip in each comparison shows her speaking without a visible microphone, even though all six clips used the same prompt. The two videos below show the data parallel results first and the pipeline parallel results second, both generated from this wording.

> A woman in her early thirties with dark hair tied back wears a navy linen blazer beside an oak drafting table inside a sunlit modern architecture studio. Soft morning sunlight streams through tall industrial windows onto rolled blueprints and warm concrete walls. She looks into the camera and speaks calmly in English with natural lip movement: 'Every space begins with how natural light moves across the room from morning until dusk.' Close-microphone female voice with subtle wooden studio room tone.

https://github.com/user-attachments/assets/6288a6ee-2eb2-4640-bb58-f1c5f82680e5

https://github.com/user-attachments/assets/0c334d18-3da5-449c-9d63-05c75ab35f00

To see whether the wording was responsible for the extra object, one additional run was made for each of the four configurations that had shown a microphone. The scene, the woman’s dialogue, and the wooden studio room tone were kept exactly as before. Only “Close-microphone female voice” was changed to “Intimate close female voice” so the prompt still described how her voice should sound.

With the revised prompt below, the microphone disappeared from all four clips. In the first rerun video, both data parallel panels show the woman speaking without a visible microphone. The second video shows the same result for pipeline parallelism at both BF16 and FP8.

> A woman in her early thirties with dark hair tied back wears a navy linen blazer beside an oak drafting table inside a sunlit modern architecture studio. Soft morning sunlight streams through tall industrial windows onto rolled blueprints and warm concrete walls. She looks into the camera and speaks calmly in English with natural lip movement: 'Every space begins with how natural light moves across the room from morning until dusk.' Intimate close female voice with subtle wooden studio room tone.

https://github.com/user-attachments/assets/8fef8831-9566-4eae-8650-3bdfa2881acf

https://github.com/user-attachments/assets/d3a45f43-547c-4c1e-8b93-204a6b52e4e5

To test image-to-video generation, the model was given the [robotic dog image](reference_images/dog_robot.jpg) and the same text prompt in all six runs. The image provided the dog’s appearance and surroundings. The prompt described how the dog should move and what the viewer should hear.

> Make this robotic dog walk forward naturally, moving all four legs in a realistic synchronized motion. Keep its original appearance and the surrounding environment unchanged. Add mechanical motor sounds and footsteps.

https://github.com/user-attachments/assets/10e7c564-9fab-4059-9cc6-a7a4601c79fe

https://github.com/user-attachments/assets/23624bac-745e-4079-90b5-9543e4096a55

- All the comparison videos were compressed to keep the files small enough to play in this README. 

- The prompt plays a large role in determining both the video and the audio that the model produces. If the audio in the robotic dog videos sounds poor, the likely cause is the wording of its prompt, since the other videos in this README and during testing, generated by the same engine, have clean and natural-sounding audio.

## Running the Project

The NVFP4 setup targets an RTX PRO 6000 Blackwell (SM 12.0) on Linux. The recorded configuration used CUDA 13.0, PyTorch 2.14.1, and FlashInfer 0.7.6.post1. A SageAttention source build needs Git, GCC, G++, and a CUDA toolkit with `nvcc` available through `CUDA_HOME` or `PATH`. For automatic checkpoint downloads, put `HF_TOKEN=<your Hugging Face read token>` in `.env` inside the engine directory. To use an existing local copy of `Lightricks/LTX-2.5-Diffusers`, pass `--checkpoint-dir /path/to/checkpoint` to each command that loads the model. Keep the supplied `reference_images/` directory in place for calibration and the mixed-workload benchmark.

```bash
cd LTX-2.5-engine
uv sync
source .venv/bin/activate

# also can use `uv run`
python -m scripts.prepare_attention
python -m scripts.calibrate_nvfp4
python -m scripts.tune_nvfp4
```

1. **Prepare attention first.** The calibration run itself uses SageAttention. The script installs a matching cached wheel or builds the pinned SageAttention source, then checks the kernel on the GPU against PyTorch attention. A build saves the wheel and its `manifest.json` in `vendor/wheels/`. If an existing installation fails the manifest check, rerun with `--force` to rebuild it.

2. **Calibrate NVFP4.** The script samples BF16 activations on the first visible GPU, chooses per-layer settings for each generation stage, and writes `scripts/nvfp4_calibration.safetensors`. It reuses a complete matching calibration.

3. **Tune NVFP4.** The tuner benchmarks kernel configurations across the visible RTX PRO 6000 GPUs. It saves measured choices in `scripts/nvfp4_autotune_anchors_sm120.json` and expands them into `scripts/nvfp4_autotune_sm120.json`, the cache used during inference. Tuning uses model shapes and can run independently of calibration. BF16 and FP8 runs only need the attention preparation step.

**Generate a clip.** Run `python -m main` for the two built-in demo requests. To generate a custom clip, pass the prompt and duration together. This example requests a six-second video with audio and writes the MP4 to `results/`, the default output directory.

```bash
# --parallelism selects independent replicas (data) or a two-GPU split (pipeline).
# --devices selects the visible CUDA indices. A single data replica can use 0.
# --precision selects nvfp4_svdquant, fp8, or bf16.
# --prompt describes the picture, motion, and sound.
# --duration-seconds sets the clip length from 3 to 20 seconds.
python -m main --parallelism data --devices 0 --precision nvfp4_svdquant \
  --prompt "A red fox walks through fresh snow at dawn. Snow crunches underfoot as a crow calls." \
  --duration-seconds 6
```

Add `--image-path reference_images/dog_robot.jpg` with a matching prompt for image-to-video generation, or `--results-dir PATH` to choose an output directory. For two independent requests on two GPUs, use `--devices 0,1 --repeat 2`. For the two-GPU pipeline, use `--parallelism pipeline --devices 0,1`.

**Profile the engine.** Install the NVIDIA Nsight Systems CLI (2024.1 or newer) and make sure `nsys` is on `PATH`. The profiling driver starts the engine, runs warm-up requests, then captures CUDA activity and the engine's named ranges for two concurrent requests in the examples below. The default capture covers Stage 1 steps 8–12 and step 24 through request completion. Use `--capture-steps` to select other windows.

```bash
python -m profiling.profile_engine --parallelism data --precision nvfp4_svdquant
python -m profiling.profile_engine --parallelism pipeline --precision nvfp4_svdquant
```

Each run creates `profiling/results/<timestamp>/`. It contains a `run.json` manifest, Nsight Systems traces in `reports/`, CSV tables and JSON summaries in `stats/`, the session log in `logs/`, and generated clips in `outputs/`. Pass `--label NAME` to use a fresh directory name.

**Run the benchmarks.** The frozen baseline expects exactly one visible GPU. The full engine benchmark needs two GPUs and runs seven configurations, covering single-GPU BF16 and both distributed modes at all three precisions.

```bash
# Frozen BF16 baseline.
python -m benchmark.benchmark_baseline

# Full engine suite, or just one configuration.
python -m benchmark.benchmark_engine
python -m benchmark.benchmark_engine --parallelism data --precision nvfp4_svdquant
```

- **Baseline.** The report is saved to `benchmark/results/baseline/benchmark_baseline_results.json`. 
- **Engine.** Latency, throughput, and GPU measurements are saved to `benchmark/results/<suite>/<precision>/results.json`, with representative MP4s beside the report. The suite directory is `single_gpu`, `data_parallel`, or `pipeline_parallel`. Use `--results-root PATH` to keep a new run separate.

The main entry point and benchmark files describe their options in their opening docstrings. The preparation scripts and profiling driver define their CLI arguments in their argument parsers. Append `--help` to a working entry point to see its options.
