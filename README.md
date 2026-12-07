# Intel AI Performance Lab

### Cross-runtime AI model benchmarking, optimization, and profiling

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![C++](https://img.shields.io/badge/C%2B%2B-17%2B-blue)](https://isocpp.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-baseline-ee4c2c)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-interchange-005CED)](https://onnx.ai/)
[![OpenVINO](https://img.shields.io/badge/OpenVINO-inference-0071C5)](https://docs.openvino.ai/)

> **Objective:** Build a reproducible AI inference performance
> engineering framework that exports a model from PyTorch, validates it
> across runtimes, benchmarks latency/throughput/resource use, evaluates
> quantization accuracy, profiles bottlenecks, and compares Python and
> C++ deployment paths---with Intel OpenVINO as a primary target.

This is an independent engineering project. It is not an Intel product
and is not affiliated with or endorsed by Intel.

------------------------------------------------------------------------

## Contents

-   [1. Why this project?](#1-why-this-project)
-   [2. Goals and deliverables](#2-goals-and-deliverables)
-   [3. Public benchmark references](#3-public-benchmark-references)
-   [4. Scope and phases](#4-scope-and-phases)
-   [5. Architecture](#5-architecture)
-   [6. Models and datasets](#6-models-and-datasets)
-   [7. Runtime and hardware matrix](#7-runtime-and-hardware-matrix)
-   [8. Metrics and definitions](#8-metrics-and-definitions)
-   [9. Benchmark methodology](#9-benchmark-methodology)
-   [10. Optimization experiments](#10-optimization-experiments)
-   [11. Profiling](#11-profiling)
-   [12. C++ and SYCL extensions](#12-c-and-sycl-extensions)
-   [13. Repository structure](#13-repository-structure)
-   [14. Environment setup](#14-environment-setup)
-   [15. Running the project](#15-running-the-project)
-   [16. Correctness and tests](#16-correctness-and-tests)
-   [17. Results and reporting](#17-results-and-reporting)
-   [18. Four-week roadmap](#18-four-week-roadmap)
-   [19. Definition of done](#19-definition-of-done)
-   [20. Limitations](#20-limitations)
-   [21. References](#21-references)

------------------------------------------------------------------------

# 1. Why this project?

High-performance inference is not simply a matter of choosing a faster
model or converting a checkpoint to a different file format. Application
performance depends on multiple layers:

-   Model architecture and operator composition.
-   Framework graph execution and operator implementation.
-   Runtime compilation and graph transformations.
-   Precision and quantization.
-   CPU/GPU/NPU architecture and supported instructions.
-   Threading, streams, batching, and asynchronous execution.
-   Memory layout, cache behavior, and host-device transfers.
-   Input preprocessing and output postprocessing.
-   Driver, runtime, compiler, and operating-system versions.

Two runtimes can produce equivalent predictions but have different
latency, throughput, memory use, and scaling behavior. An optimization
that improves throughput may increase single-request latency or memory
consumption.

This project treats inference optimization as a measured engineering
process:

1.  Establish a trusted baseline.
2.  Export and validate the model.
3.  Execute it through multiple runtimes.
4.  Measure performance under controlled conditions.
5.  Identify the actual bottleneck.
6.  Apply one optimization at a time.
7.  Re-run correctness and performance tests.
8.  Document trade-offs and reproducible results.

## Questions this project should answer

-   How do PyTorch, ONNX Runtime, and OpenVINO compare on the same
    model?
-   How does performance change between FP32, FP16, and INT8?
-   How do batch size, request count, and thread count affect latency
    and throughput?
-   Does asynchronous inference improve throughput?
-   Is the application compute-bound, memory-bound,
    synchronization-bound, or preprocessing-bound?
-   Does a faster runtime preserve model accuracy?
-   What changes when OpenVINO is called from Python versus C++?
-   Can a SYCL kernel accelerate preprocessing after data-transfer costs
    are included?

# 2. Goals and deliverables

  -----------------------------------------------------------------------
  Area                    Deliverable             Evidence
  ----------------------- ----------------------- -----------------------
  Model export            PyTorch to ONNX         Export script and graph
                                                  validation

  Runtime enablement      PyTorch, ONNX Runtime,  Common inference
                          OpenVINO                interface

  Correctness             Cross-runtime           Numerical and
                          comparison              task-level tests

  Benchmarking            Repeatable benchmark    CSV/JSON results
                          runner                  

  Performance             Latency, throughput,    Per-run metrics
                          memory, utilization     

  Quantization            FP16/INT8 experiments   Accuracy-performance
                          where supported         comparison

  Profiling               CPU and runtime-level   Profiler traces and
                          analysis                findings

  C++                     OpenVINO C++ inference  Buildable executable

  Parallelism             Thread/request-count    Scaling plots
                          experiments             

  SYCL                    Optional preprocessing  CPU-versus-SYCL
                          kernel                  comparison

  Quality                 Tests, configs,         Reproducible repository
                          documentation, CI       
  -----------------------------------------------------------------------

### Non-goals

-   Building a new deep learning framework.
-   Training a large model from scratch.
-   Claiming universal runtime rankings from one computer.
-   Comparing results from different hardware as if they were
    equivalent.
-   Presenting vendor-published numbers as locally reproduced results.
-   Optimizing a kernel before profiling shows it is a bottleneck.

# 3. Public benchmark references

The figures below are **published reference measurements**, not results
produced by this repository. They help select workloads and understand
the performance range of current systems.

## 3.1 Intel OpenVINO 2025 benchmarks

Intel's *Edge AI Handbook: A Practical Approach* (Document 873131-1.0,
January 2026) publishes OpenVINO 2025 results for ResNet50, YOLO11,
Qwen3-8B, Gemma3-4B, and Stable Diffusion across selected Intel
platforms.

### ResNet50

  Device                     Precision   Latency (ms)   Throughput (FPS)
  ------------------------ ----------- -------------- ------------------
  Core Ultra 7 265H iGPU          FP16           1.32             749.11
  Core Ultra 9 288V iGPU          FP16           1.48             683.85
  Core Ultra 7 155H iGPU          FP16           2.39             366.83
  Core Ultra 7 265H CPU           INT8           2.56             594.78
  Core Ultra 7 265H iGPU          INT8           0.85           1,172.92
  Core Ultra 7 265H NPU           INT8           1.48             836.85
  Intel Arc B580 dGPU             INT8           0.37           1,464.16

### YOLO11

  Device                     Precision   Latency (ms)   Throughput (FPS)
  ------------------------ ----------- -------------- ------------------
  Core Ultra 7 265H iGPU          INT8           2.94             343.97
  Core Ultra 7 155H iGPU          INT8           3.17             271.16
  Core Ultra 7 265H CPU           INT8          10.37             218.86
  Intel Arc B580 dGPU             INT8           1.65             514.59
  Intel Arc A750E dGPU            INT8           3.44             425.29
  Intel Arc A770M dGPU            INT8           4.27             335.80

### LLM reference figures

  ------------------------------------------------------------------------
  Model        Precision    Platform          First-token       Throughput
                                                  latency 
  ------------ ------------ ------------ ---------------- ----------------
  Qwen3-8B     INT4         Core Ultra 9        521.28 ms   21.09 tokens/s
                            288V iGPU                     

  Qwen3-8B     INT4         Intel Arc           154.27 ms   67.11 tokens/s
                            B580 dGPU                     

  Gemma3-4B    INT4         Core Ultra 7         1,498 ms   22.60 tokens/s
                            155H iGPU                     

  Gemma3-4B    INT4         Intel Arc           148.74 ms   53.96 tokens/s
                            B580 dGPU                     
  ------------------------------------------------------------------------

**Interpretation and caveats**

-   These are vendor-published measurements for the listed
    hardware/software configurations.
-   They are context and reference points, not targets or guarantees for
    another machine.
-   Latency and throughput are separate modes. Throughput may use
    concurrent requests and batching; it is not necessarily the
    reciprocal of single-request latency.
-   A result is meaningful only with its model, precision, input shape,
    device, runtime version, and benchmark configuration.
-   Intel's handbook notes that INT8 quantization can incur an accuracy
    penalty in exchange for performance.

Source: [Intel Edge AI Handbook: A Practical Approach (January
2026)](https://cdrdv2-public.intel.com/873131/873131_Edge_AI_Handbook_Rev1.0.pdf),
especially Tables 2--15.

## 3.2 Public model reference: TorchVision ResNet50

TorchVision publishes the following metadata for
`ResNet50_Weights.IMAGENET1K_V2`:

  Attribute                           Public reference
  --------------------------------- ------------------
  Parameters                                25,557,032
  GFLOPs (TorchVision convention)                 4.09
  ImageNet-1K top-1 accuracy                   80.858%
  ImageNet-1K top-5 accuracy                   95.434%
  Weight file size                             97.8 MB
  Evaluation crop                            224 × 224

Use the exact preprocessing associated with the selected weights. For
V2, TorchVision documents resize to 232 pixels, center crop to 224
pixels, rescaling to \[0, 1\], and channel normalization.

Source: [TorchVision ResNet50 model
documentation](https://docs.pytorch.org/vision/master/models/generated/torchvision.models.resnet50.html).

## 3.3 Standardized benchmark context: MLPerf Inference

MLPerf Inference documents a ResNet50-v1.5 workload with:

-   ImageNet-2012 validation set: 50,000 images.
-   Parameters: 25.6 million.
-   FLOPs: 3.8 billion under the MLPerf workload definition.
-   Reference accuracy: 76.46%.
-   Server scenario latency constraint: 15 ms.

These describe the MLPerf ResNet50-v1.5 workload, not necessarily the
exact TorchVision V2 checkpoint used in this project. Do not mix their
accuracy numbers or FLOP conventions.

Sources: [MLPerf Inference
documentation](https://docs.mlcommons.org/inference/) and [MLPerf v5.0
results](https://docs.mlcommons.org/inference_results_v5.0/).

# 4. Scope and phases

## Phase 1 --- Common inference baseline

-   Load a pretrained PyTorch model.
-   Run a fixed evaluation dataset.
-   Export to ONNX.
-   Run inference using ONNX Runtime.
-   Convert/load through OpenVINO.
-   Compare outputs and task-level accuracy.
-   Save model metadata and runtime versions.

**Exit condition:** all enabled runtimes pass correctness checks on the
same test samples.

## Phase 2 --- Benchmark engine

-   Implement warm-up and timed measurement phases.
-   Measure latency percentiles and throughput.
-   Sweep batch sizes and inference request counts.
-   Record CPU and process memory information.
-   Save raw per-run data and environment metadata.

**Exit condition:** benchmark runs produce machine-readable results and
reproducible configurations.

## Phase 3 --- Precision and quantization

-   Establish FP32 baseline.
-   Evaluate FP16 where supported.
-   Evaluate INT8 using representative calibration data.
-   Compare accuracy and performance.
-   Record conversion and calibration settings.

**Exit condition:** every quantized model has an accuracy report and
performance result.

## Phase 4 --- Profiling

-   Profile Python/framework overhead.
-   Profile OpenVINO inference.
-   Use Linux system tools and Intel VTune where available.
-   Identify hot functions, thread behavior, cache/memory issues, and
    synchronization overhead.
-   Document at least two measured bottlenecks and experiments
    addressing them.

**Exit condition:** optimization decisions are supported by profiler
evidence.

## Phase 5 --- C++ and asynchronous inference

-   Implement OpenVINO C++ inference.
-   Add configurable request count and thread settings.
-   Compare Python and C++ application overhead.
-   Evaluate synchronous and asynchronous execution.

**Exit condition:** C++ passes the same correctness tests and produces
comparable benchmark records.

## Phase 6 --- SYCL extension

-   Implement one simple image preprocessing operation in SYCL.
-   Keep a scalar C++ CPU implementation as reference.
-   Validate numerical equivalence.
-   Measure kernel time separately from data-transfer and end-to-end
    time.

**Exit condition:** the report explains whether SYCL helped on the
tested device and why.

# 5. Architecture

``` text
                    ┌──────────────────────┐
                    │  Pretrained PyTorch  │
                    │        Model         │
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │   Model Exporter     │
                    │      PyTorch         │
                    │         ↓            │
                    │        ONNX          │
                    └──────────┬───────────┘
                               │
              ┌────────────────┼─────────────────┐
              │                │                 │
      ┌───────▼──────┐ ┌───────▼──────┐ ┌────────▼───────┐
      │   PyTorch    │ │ ONNX Runtime │ │   OpenVINO     │
      │   Backend    │ │   Backend    │ │    Backend     │
      └───────┬──────┘ └───────┬──────┘ └────────┬───────┘
              └────────────────┼─────────────────┘
                               │
                    ┌──────────▼───────────┐
                    │ Correctness Checker │
                    │ Numerical + Accuracy│
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │ Benchmark Controller │
                    │ Warmup / Runs / Sweep│
                    └──────────┬───────────┘
                               │
             ┌─────────────────┼──────────────────┐
             │                 │                  │
      ┌──────▼─────┐    ┌──────▼──────┐    ┌──────▼──────┐
      │  Latency   │    │ Throughput  │    │  Resource   │
      │  Metrics   │    │   Metrics   │    │  Metrics    │
      └──────┬─────┘    └──────┬──────┘    └──────┬──────┘
             └─────────────────┼──────────────────┘
                               │
                    ┌──────────▼───────────┐
                    │ Results + Metadata   │
                    │ CSV / JSON / Plots   │
                    └──────────────────────┘
```

### Design principles

1.  **One model contract:** every backend receives the same logical
    input tensor and produces a compatible output tensor.
2.  **One evaluation set:** compare runtimes using the same samples and
    labels.
3.  **Separate inference from preprocessing:** report model-only and
    end-to-end performance separately.
4.  **No hidden tuning:** persist runtime settings and benchmark
    arguments.
5.  **Correctness before speed:** reject performance results from models
    that fail validation.
6.  **Immutable raw data:** reports and plots should be reproducible
    from raw measurements.

# 6. Models and datasets

## 6.1 Primary model: ResNet50

Use TorchVision's pretrained `ResNet50_Weights.IMAGENET1K_V2`.

Why ResNet50?

-   Publicly documented model metadata and accuracy.
-   Widely used image-classification workload.
-   Supported by PyTorch, ONNX, and OpenVINO workflows.
-   Large enough to expose runtime and threading differences.
-   Small enough to benchmark on developer hardware.

Suggested fixed input:

``` text
Shape:       [N, 3, 224, 224]
Layout:      NCHW
Data type:   FP32 baseline
Color:       RGB
Normalization:
  mean = [0.485, 0.456, 0.406]
  std  = [0.229, 0.224, 0.225]
```

Use the official transform associated with the selected checkpoint
rather than approximating it.

## 6.2 Optional second model: YOLO11n

After ResNet50 works, add Ultralytics YOLO11n for object detection. This
introduces a different operator mix and makes
preprocessing/postprocessing more visible.

Intel's January 2026 handbook lists a YOLO11 workload with 640 × 640
input, 3 million parameters, and 6.50 GFLOPs in its model information
table.

Do not assume every YOLO export has identical output semantics. Validate
box decoding, confidence thresholds, NMS, and class mapping separately.

## 6.3 Dataset strategy

For the first version, use ImageNet-1K validation data if available and
permitted by its terms. A smaller public dataset or deterministic subset
can be used during development.

  -----------------------------------------------------------------------
  Purpose                                          Suggested sample count
  ------------------------------ ----------------------------------------
  Smoke test                                               32--100 images

  Correctness test                                      500--1,000 images

  Final evaluation               Full available validation split; ideally
                                        50,000 ImageNet validation images
  -----------------------------------------------------------------------

A small deterministic subset is useful for rapid iteration but must not
be presented as full-dataset accuracy.

Record dataset name/version, split, sample count, sample manifest hash,
preprocessing, label mapping, license, and access conditions.

# 7. Runtime and hardware matrix

## 7.1 Runtime matrix

  -----------------------------------------------------------------------
  Backend                 Initial device          Precision experiments
  ----------------------- ----------------------- -----------------------
  PyTorch                 CPU; CUDA if available  FP32, FP16 where
                                                  supported

  ONNX Runtime            CPU; CUDA if available  FP32, FP16/INT8 where
                                                  supported

  OpenVINO                CPU                     FP32, FP16, INT8

  OpenVINO                Intel GPU/NPU if        Supported precisions
                          available               

  OpenVINO C++            CPU initially           Same validated model
                                                  variants
  -----------------------------------------------------------------------

Do not assume a provider or precision is available because it appears in
this table. Detect available devices and capabilities at runtime and
record them.

## 7.2 Hardware inventory

Capture this for every benchmark session:

  Category       Required information
  -------------- ---------------------------------------------------
  CPU            Vendor, model, physical/logical cores, frequency
  GPU            Vendor, model, memory, driver
  NPU            Model and driver/runtime, if present
  RAM            Total memory
  OS             Distribution and kernel/build
  Python         Version
  Compiler       Name and version
  PyTorch        Version
  ONNX Runtime   Version and execution providers
  OpenVINO       Version and available devices
  Power          Power mode/governor, where accessible
  Thermal        Temperature/throttling observations, if available

An NVIDIA GPU does not validate Intel GPU or NPU performance. OpenVINO
CPU experiments can be run on supported systems, but Intel accelerator
conclusions require the relevant Intel hardware and driver stack.

# 8. Metrics and definitions

Every metric must have a precise definition and unit.

## 8.1 Latency

Latency is the time taken by one inference request. Record mean,
median/P50, P90, P95, P99, minimum, and maximum.

Report at least:

-   **Model-only latency:** inference call only, excluding image
    decoding and preprocessing.
-   **Pipeline latency:** preprocessing + inference + postprocessing.
-   **Cold-start time:** process startup, model loading, compilation,
    and first inference, reported separately.

## 8.2 Throughput

\[ `\text{Throughput}`{=tex} =
`\frac{\text{Number of completed samples}}{\text{Measurement duration}}`{=tex}
\]

Report images/second or inferences/second and include batch size and
concurrency.

Throughput and latency are not interchangeable. A high-throughput
configuration may use concurrent requests and have higher individual
request latency.

## 8.3 Speedup

\[ `\text{Speedup}`{=tex} =
`\frac{T_{\text{baseline}}}{T_{\text{optimized}}}`{=tex} \]

State the baseline and timing boundary.

## 8.4 Relative latency change

\[ `\text{Latency reduction (\%)}`{=tex} =
`\frac{T_{\text{baseline}} - T_{\text{optimized}}}`{=tex}
{T\_{`\text{baseline}`{=tex}}} `\times 100`{=tex} \]

## 8.5 Model size

Record file size on disk, parameter count, serialized precision where
known, and runtime memory separately. A smaller model file does not
guarantee proportionally lower runtime memory.

## 8.6 Accuracy and numerical correctness

For classification: - Top-1 and top-5 accuracy. - Prediction agreement
with the reference backend. - Maximum and mean absolute output
difference. - Maximum relative error, with safe handling near zero.

For quantized models: - Absolute accuracy change in percentage points. -
Relative accuracy change, if useful. - Class-wise accuracy for error
analysis.

For object detection: - mAP at stated IoU thresholds. - Precision and
recall. - Detection agreement after matching boxes. - NMS and
postprocessing settings.

## 8.7 Resource metrics

Where available, collect process RSS/peak RSS, CPU utilization, CPU
frequency/temperature, GPU utilization/memory, NPU utilization, and
power/energy.

Do not report estimated power as measured power.

# 9. Benchmark methodology

A performance result is only useful if the measurement method is
controlled.

## 9.1 Initial protocol

  Setting                                               Initial value
  --------------------------------- ---------------------------------
  Warm-up requests                                                100
  Repetitions                                                       5
  Timed duration                        60 seconds per throughput run
  Batch sizes                                             1, 4, 8, 16
  Request counts                                           1, 2, 4, 8
  Latency percentiles                              P50, P90, P95, P99
  Correctness subset                               500--1,000 samples
  Final classification evaluation     Full available validation split

These are project protocol choices, not vendor benchmark settings.
Increase measurement duration or sample count if results are unstable.

## 9.2 Standard procedure

1.  Record hardware, OS, driver, runtime, and model metadata.
2.  Load the model and record load/compile time.
3.  Run warm-up requests; exclude them from steady-state latency.
4.  Run a fixed measurement interval or request count.
5.  Repeat at least five times.
6.  Store raw measurements for every repetition.
7.  Calculate percentiles, mean, standard deviation, and throughput.
8.  Run correctness evaluation on the same model artifact.
9.  Save exact configuration and command line.

## 9.3 Control the environment

-   Close unrelated CPU/GPU workloads.
-   Use the same power mode.
-   Avoid thermal throttling.
-   Keep model and input shape constant.
-   Keep preprocessing consistent.
-   Separate first-run compilation from steady-state inference.
-   Record thread count, affinity, request count, and batch size.
-   Do not compare single-thread latency with multi-stream throughput.

## 9.4 Latency mode versus throughput mode

**Latency mode** - Usually batch size 1. - Minimize queueing and
concurrency. - Focus on time per request. - Relevant for interactive and
real-time workloads.

**Throughput mode** - Multiple concurrent requests and/or larger
batches. - Focus on completed samples per second. - May use more memory
and increase per-request latency. - Relevant for servers and high-volume
processing.

OpenVINO provides high-level performance hints for latency and
throughput. Start with these hints before manually tuning low-level
settings.

Reference: [OpenVINO Benchmark
Tool](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html).

# 10. Optimization experiments

Each experiment should change one variable at a time and preserve a
baseline.

## Experiment 1 --- Runtime comparison

Compare PyTorch eager, ONNX Runtime CPU, OpenVINO CPU, and other
supported providers/devices.

Questions: - Which runtime has the lowest batch-1 latency? - Which
provides the best throughput? - How much model loading/compilation
overhead exists? - Are outputs numerically consistent?

## Experiment 2 --- Precision comparison

Compare FP32, FP16, and INT8 where supported.

For INT8: - Use representative calibration samples. - Save calibration
configuration and sample manifest. - Measure task-level accuracy after
quantization. - Identify layers/operators contributing to accuracy loss
where tooling permits.

Do not call an INT8 model accuracy-preserving until evaluation
demonstrates it.

## Experiment 3 --- Batch size

Sweep batch sizes `1, 4, 8, 16`. Measure per-sample latency, batch
latency, throughput, and peak memory. Larger batches may improve
throughput but may not suit real-time workloads.

## Experiment 4 --- Threading and streams

Sweep CPU thread counts and inference request counts. Example thread
sweep: `1, 2, 4, 8, physical-core-count`, adjusted for the tested CPU.

Questions: - Does throughput scale with thread count? - Does latency
worsen under contention? - Does thread pinning help? - Is the model
compute-bound or memory-bound?

## Experiment 5 --- Synchronous versus asynchronous inference

Compare synchronous single request with asynchronous execution and
multiple requests in flight. Measure request latency and total
throughput separately. Include queueing time if available.

## Experiment 6 --- Preprocessing

Benchmark image decode, resize, color conversion, normalization, layout
conversion, and tensor copies separately. Compare preprocessing-only and
end-to-end time.

## Experiment 7 --- C++ versus Python

Use the same OpenVINO model, input shape, device, precision, and
comparable execution settings. Separate application overhead, runtime
inference, input construction, and memory-copy time.

Do not claim C++ is inherently faster based on one end-to-end run with
different settings.

## Experiment 8 --- SYCL preprocessing kernel

Choose a deterministic operation such as normalization or channel-wise
scaling. Implement a scalar C++ CPU reference and SYCL kernel. Measure
numerical error, kernel time, transfer time, and end-to-end time.

A SYCL kernel that is faster in isolation may still be slower end-to-end
if transfer and synchronization dominate.

# 11. Profiling

Profiling should guide optimization, not merely decorate the README.

  -----------------------------------------------------------------------
  Tool                                Use
  ----------------------------------- -----------------------------------
  PyTorch Profiler                    Operator-level framework profiling

  OpenVINO performance counters       Layer/operator execution
                                      information

  Linux `perf`                        CPU hotspots and hardware counters

  `htop` / `top`                      Process and CPU monitoring

  `/usr/bin/time -v`                  Wall time and resource information

  Intel VTune Profiler                CPU hotspots, threading, memory and
                                      accelerator analysis

  NVIDIA Nsight Systems               CUDA application timeline, where
                                      NVIDIA hardware is used
  -----------------------------------------------------------------------

Intel VTune can help investigate hot functions, CPU/GPU utilization,
threading, cache misses, memory bandwidth, and accelerator offload.

References: - [Intel VTune
Profiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html) -
[VTune Memory Usage
View](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/memory-usage-view.html)

## Required profiling case studies

Complete at least two:

### Case study A --- CPU thread scaling

1.  Run batch-1 and throughput benchmarks at different thread counts.
2.  Capture CPU utilization and frequency.
3.  Profile hotspots.
4.  Determine whether scaling is limited by compute, memory,
    synchronization, or runtime overhead.
5.  Change one setting or implementation detail.
6.  Re-run and report the result.

### Case study B --- Preprocessing or memory bottleneck

1.  Measure preprocessing separately.
2.  Capture the end-to-end timeline.
3.  Check copies, layout conversions, allocations, and synchronization.
4.  Optimize one bottleneck.
5.  Confirm task-level output is unchanged.
6.  Report end-to-end improvement, not only isolated operation time.

For each case study include hypothesis, baseline measurement, profiler
evidence, change, result, trade-offs, and limitations.

# 12. C++ and SYCL extensions

## 12.1 C++ inference application

Required functionality: - Load an OpenVINO model. - Select target
device. - Configure input shape and precision. - Configure inference
request count. - Run synchronous and asynchronous inference where
supported. - Measure latency and throughput. - Save machine-readable
output. - Validate output against the Python reference.

Intended CLI:

``` bash
./ov_infer \
  --model models/openvino/resnet50.xml \
  --device CPU \
  --input data/sample_images/ \
  --batch-size 1 \
  --requests 1 \
  --mode latency \
  --output results/cpp_cpu_latency.json
```

This is the target interface; implement the arguments before using the
command.

C++ topics to demonstrate: RAII, ownership, `std::chrono`, thread-safe
result collection, exception handling, CMake, asynchronous request
lifecycle, and avoiding unnecessary copies.

## 12.2 SYCL extension

SYCL is an optional advanced extension, not a prerequisite for the first
working release.

Suggested normalization kernel:

\[ y\_{c,h,w} = `\frac{x_{c,h,w}/255 - \mu_c}{\sigma_c}`{=tex} \]

Compare scalar CPU C++, optimized CPU if desired, and SYCL device
implementation.

Validate maximum/mean absolute error, output shape/layout, kernel time,
transfer time, and end-to-end preprocessing time. Claim Intel GPU
execution only when using a SYCL-capable Intel device and supported
compiler/runtime. If only a CPU SYCL backend is available, document that
accurately.

# 13. Repository structure

``` text
intel-ai-performance-lab/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
│
├── configs/
│   ├── resnet50_fp32.yaml
│   ├── resnet50_int8.yaml
│   ├── benchmark_cpu.yaml
│   └── benchmark_openvino.yaml
│
├── models/
│   ├── pytorch/
│   ├── onnx/
│   └── openvino/
│
├── data/
│   ├── manifests/
│   └── sample_images/
│
├── src/
│   ├── common/
│   │   ├── config.py
│   │   ├── device_info.py
│   │   └── metadata.py
│   ├── export/
│   │   ├── export_onnx.py
│   │   └── convert_openvino.py
│   ├── backends/
│   │   ├── base.py
│   │   ├── pytorch_backend.py
│   │   ├── onnx_backend.py
│   │   └── openvino_backend.py
│   ├── validation/
│   │   ├── compare_outputs.py
│   │   ├── evaluate_accuracy.py
│   │   └── quantization_eval.py
│   ├── benchmark/
│   │   ├── runner.py
│   │   ├── latency.py
│   │   ├── throughput.py
│   │   ├── resources.py
│   │   └── report.py
│   └── profiling/
│       ├── pytorch_profile.py
│       └── system_profile.sh
│
├── cpp/
│   ├── CMakeLists.txt
│   ├── include/
│   └── src/
├── sycl/
│   ├── CMakeLists.txt
│   └── src/
├── tests/
│   ├── test_export.py
│   ├── test_backend_consistency.py
│   ├── test_accuracy.py
│   └── test_benchmark_schema.py
├── scripts/
│   ├── collect_system_info.sh
│   ├── run_smoke_test.sh
│   └── run_benchmark_matrix.sh
├── results/
│   ├── raw/
│   ├── processed/
│   ├── plots/
│   └── reports/
└── docs/
    ├── benchmark_protocol.md
    ├── profiling_case_studies.md
    ├── optimization_log.md
    └── hardware_inventory.md
```

Do not commit large model files or datasets. Store download
instructions, checksums, and dataset manifests instead.

# 14. Environment setup

The following is a starting point. Pin exact versions after validating
compatibility on the target machine.

## 14.1 Ubuntu system dependencies

``` bash
sudo apt update
sudo apt install -y \
  build-essential \
  cmake \
  git \
  python3 \
  python3-venv \
  python3-pip \
  pkg-config \
  linux-tools-common \
  linux-tools-generic
```

Some profiling features require additional kernel permissions or
packages. Intel GPU/NPU use also requires compatible hardware, drivers,
and runtime configuration.

## 14.2 Python environment

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd intel-ai-performance-lab

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install torch torchvision
pip install onnx onnxruntime
pip install openvino
pip install numpy pandas matplotlib psutil pyyaml
pip install pytest
```

For CUDA-enabled ONNX Runtime or PyTorch, install package builds
compatible with the installed driver/CUDA stack. Do not install CPU and
GPU variants blindly into the same environment.

## 14.3 Verify installations

``` bash
python - <<'PY'
import torch
import onnx
import openvino as ov
import onnxruntime as ort

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("ONNX:", onnx.__version__)
print("ONNX Runtime:", ort.__version__)
print("Execution providers:", ort.get_available_providers())
print("OpenVINO:", ov.__version__)
print("OpenVINO devices:", ov.Core().available_devices)
PY
```

# 15. Running the project

The commands below define the intended workflow. Implement script names
and CLI options consistently with this documentation.

## Step 1 --- Collect hardware/software information

``` bash
bash scripts/collect_system_info.sh
```

Save under `results/raw/<run_id>/system_info.json`.

## Step 2 --- Export PyTorch to ONNX

``` bash
python -m src.export.export_onnx \
  --model resnet50 \
  --weights IMAGENET1K_V2 \
  --opset 17 \
  --output models/onnx/resnet50.onnx
```

Record exporter versions, opset, input/output names and shapes,
dynamic/static dimensions, warnings, and model checksum.

## Step 3 --- Validate ONNX

``` bash
python -m src.validation.compare_outputs \
  --reference pytorch \
  --candidate onnx \
  --model models/onnx/resnet50.onnx \
  --samples 100
```

## Step 4 --- Convert or load with OpenVINO

``` bash
python -m src.export.convert_openvino \
  --model models/onnx/resnet50.onnx \
  --output models/openvino/resnet50
```

OpenVINO can load supported ONNX models directly. Keep the conversion
path explicit in experiment metadata.

## Step 5 --- Run correctness evaluation

``` bash
python -m src.validation.evaluate_accuracy \
  --model resnet50 \
  --backends pytorch onnx openvino \
  --dataset-config configs/resnet50_fp32.yaml
```

## Step 6 --- Run latency benchmark

``` bash
python -m src.benchmark.runner \
  --model resnet50 \
  --backends pytorch onnx openvino \
  --device CPU \
  --mode latency \
  --batch-sizes 1 \
  --warmup 100 \
  --repetitions 5 \
  --duration 60 \
  --output results/raw/
```

## Step 7 --- Run throughput sweep

``` bash
python -m src.benchmark.runner \
  --model resnet50 \
  --backends pytorch onnx openvino \
  --device CPU \
  --mode throughput \
  --batch-sizes 1 4 8 16 \
  --requests 1 2 4 8 \
  --warmup 100 \
  --repetitions 5 \
  --duration 60 \
  --output results/raw/
```

## Step 8 --- Use the official OpenVINO benchmark tool

``` bash
# Latency-oriented run
benchmark_app \
  -m models/openvino/resnet50.xml \
  -d CPU \
  -hint latency \
  -t 60 \
  -report_type average_counters \
  -report_folder results/raw/openvino_latency

# Throughput-oriented run
benchmark_app \
  -m models/openvino/resnet50.xml \
  -d CPU \
  -hint throughput \
  -t 60 \
  -report_type average_counters \
  -report_folder results/raw/openvino_throughput
```

Use Intel GPU/NPU device names only after confirming that the installed
runtime exposes the device and the driver supports it.

## Step 9 --- Generate reports

``` bash
python -m src.benchmark.report \
  --input results/raw/ \
  --output results/reports/latest/
```

# 16. Correctness and tests

Performance tests must never silently accept an incorrect model.

### Export validation

-   ONNX model loads successfully.
-   Input/output names and shapes are correct.
-   ONNX checker passes.
-   Dynamic axes behave as expected if enabled.

### Runtime consistency

-   Same input tensor is sent to each backend.
-   Output shape and dtype are checked.
-   Numerical difference is computed.
-   Top-1 prediction agreement is reported.

### Dataset-level accuracy

-   Identical sample IDs and labels.
-   Identical preprocessing.
-   Full configured subset evaluated.
-   Top-1 and top-5 accuracy reported.

### Quantization validation

-   Quantized model compared with FP32 baseline.
-   Absolute accuracy change reported in percentage points.
-   Class-wise degradation checked.
-   Test fails if configured accuracy tolerance is exceeded.

### Benchmark schema

-   Unique run ID.
-   Hardware/software metadata present.
-   Timing units explicit.
-   Batch size, request count, and precision present.
-   Invalid/incomplete measurements rejected.

Run tests:

``` bash
pytest -q
```

# 17. Results and reporting

## 17.1 Run metadata schema

Every run should save metadata similar to:

``` json
{
  "run_id": "example_resnet50_openvino_cpu_fp32",
  "model": "resnet50",
  "model_checksum": "REPLACE_WITH_SHA256",
  "backend": "openvino",
  "device": "CPU",
  "precision": "FP32",
  "input_shape": [1, 3, 224, 224],
  "batch_size": 1,
  "inference_requests": 1,
  "mode": "latency",
  "warmup_requests": 100,
  "repetitions": 5,
  "measurement_duration_seconds": 60,
  "runtime_version": "RECORD_AT_RUNTIME",
  "driver_version": "RECORD_AT_RUNTIME",
  "hardware": "RECORD_AT_RUNTIME"
}
```

This is a schema example, not a measured result.

## 17.2 Results table template

Populate this table only with measurements produced by this project.

  -------------------------------------------------------------------------------------
  Backend    Device     Precision    Batch P50 (ms) P95 (ms)      FPS Peak RSS    Top-1
                                                                          (MB)      (%)
  ---------- -------- ----------- -------- -------- -------- -------- -------- --------
  PyTorch    CPU             FP32        1      ---      ---      ---      ---      ---

  ONNX       CPU             FP32        1      ---      ---      ---      ---      ---
  Runtime                                                                      

  OpenVINO   CPU             FP32        1      ---      ---      ---      ---      ---

  OpenVINO   CPU             INT8        1      ---      ---      ---      ---      ---
  -------------------------------------------------------------------------------------

## 17.3 Optimization log

  ----------------------------------------------------------------------------
  Experiment      Baseline    Change      Result      Accuracy    Conclusion
                                                      impact      
  --------------- ----------- ----------- ----------- ----------- ------------
  Runtime         PyTorch     OpenVINO    Pending     Pending     Pending

  Precision       FP32        INT8        Pending     Pending     Pending

  Threads         1           2/4/8/...   Pending     N/A         Pending

  Requests        1           Multiple    Pending     N/A         Pending

  Preprocessing   CPU         SYCL        Pending     Pending     Pending
  ----------------------------------------------------------------------------

## 17.4 Required plots

1.  P50/P95 latency by runtime.
2.  Throughput by batch size.
3.  Throughput by inference request count.
4.  Accuracy versus precision.
5.  Peak memory by runtime/precision.
6.  CPU utilization and thread scaling.
7.  End-to-end latency breakdown.
8.  Before/after profiling case study.

Every chart must identify hardware and relevant configuration.

# 18. Four-week roadmap

## Week 1 --- Runtime enablement

-   Create repository and Python environment.
-   Load pretrained ResNet50.
-   Export ONNX.
-   Integrate ONNX Runtime.
-   Integrate OpenVINO CPU.
-   Implement output comparison and a small accuracy test.

**Deliverable:** all three Python backends execute the same model and
pass correctness checks.

## Week 2 --- Benchmarking and quantization

-   Implement repeatable warm-up and measurement.
-   Add latency percentiles and throughput.
-   Add batch/request-count sweeps.
-   Save JSON/CSV and environment metadata.
-   Run FP16/INT8 experiments where supported.

**Deliverable:** reproducible performance/accuracy reports.

## Week 3 --- Profiling and C++

-   Profile framework and runtime execution.
-   Use `perf` and VTune where available.
-   Investigate CPU thread scaling.
-   Implement OpenVINO C++ inference.
-   Compare synchronous and asynchronous execution.

**Deliverable:** C++ inference executable and at least two profiling
case studies.

## Week 4 --- SYCL and engineering quality

-   Implement a simple SYCL preprocessing kernel if hardware/toolchain
    permits.
-   Add correctness tests and CI.
-   Produce plots and technical reports.
-   Document environment and reproduction steps.
-   Record a short demonstration.

**Deliverable:** portfolio-ready repository with results, profiling
evidence, and reproducible instructions.

# 19. Definition of done

-   [ ] PyTorch, ONNX Runtime, and OpenVINO execute the same model.
-   [ ] Runtime outputs pass numerical and task-level correctness
    checks.
-   [ ] Model and environment metadata are saved for every benchmark.
-   [ ] Latency and throughput are measured separately.
-   [ ] P50/P90/P95/P99 are reported.
-   [ ] Batch-size and request-count sweeps are available.
-   [ ] FP32 and at least one supported lower-precision path are
    compared.
-   [ ] Quantization accuracy impact is documented.
-   [ ] At least two bottlenecks are investigated with profiling
    evidence.
-   [ ] C++ inference application builds and runs.
-   [ ] SYCL extension is implemented or its hardware/toolchain
    limitation is documented.
-   [ ] Automated tests run successfully.
-   [ ] Reports and plots can be regenerated from raw results.
-   [ ] No placeholder or vendor-published result is represented as a
    local measurement.

# 20. Limitations

1.  **Hardware availability:** OpenVINO CPU execution can be explored on
    supported systems, but Intel GPU/NPU measurements require compatible
    hardware, drivers, and runtime support.
2.  **Cross-vendor comparison:** NVIDIA and Intel results are not
    controlled comparisons unless workload, precision, software, power
    limits, and measurement protocol are aligned.
3.  **Runtime support:** Operators and precisions differ by
    backend/device. Unsupported operations may fall back or prevent
    compilation.
4.  **Quantization:** INT8/FP16 speedups are workload- and
    hardware-dependent. Always report accuracy impact.
5.  **Benchmark noise:** Frequency scaling, thermal state, background
    activity, and power settings affect results.
6.  **Latency versus throughput:** Do not derive one from the other
    without matching batch, concurrency, and queueing conditions.
7.  **Public references:** Intel and MLPerf results are contextual
    references, not project measurements or guarantees.
8.  **SYCL:** A working SYCL kernel on one device does not prove
    acceleration on another.

# 21. References

## Intel

1.  [Intel Edge AI Handbook: A Practical Approach (January
    2026)](https://cdrdv2-public.intel.com/873131/873131_Edge_AI_Handbook_Rev1.0.pdf)
    --- OpenVINO 2025 benchmark tables, hardware configurations,
    profiling, quantization, and optimization.
2.  [OpenVINO Benchmark
    Tool](https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html)
    --- benchmark application, latency/throughput modes, and reporting.
3.  [Getting Performance Numbers with
    OpenVINO](https://docs.openvino.ai/2024/about-openvino/performance-benchmarks/getting-performance-numbers.html)
    --- benchmark methodology and performance hints.
4.  [Intel VTune
    Profiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html)
    --- CPU, GPU, threading, and memory bottleneck analysis.
5.  [VTune Memory Usage
    View](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/memory-usage-view.html)
    --- cache misses, memory bandwidth, and NUMA analysis.
6.  [OpenVINO Performance
    Benchmarks](https://docs.openvino.ai/2024/about-openvino/performance-benchmarks.html)
    --- published benchmark context and KPI definitions.

## Model and benchmark references

7.  [TorchVision
    ResNet50](https://docs.pytorch.org/vision/master/models/generated/torchvision.models.resnet50.html)
    --- pretrained weights, accuracy, parameters, FLOPs, and
    preprocessing.
8.  [MLPerf Inference
    documentation](https://docs.mlcommons.org/inference/) ---
    standardized workloads and reference constraints.
9.  [MLPerf Inference v5.0
    results](https://docs.mlcommons.org/inference_results_v5.0/) ---
    published inference submissions.

------------------------------------------------------------------------

## Final note

The objective is not to prove that one runtime is always faster. The
objective is to demonstrate that you can establish a trustworthy
baseline, enable a model on a new runtime/device, validate correctness,
design fair benchmarks, interpret profiler evidence, optimize the actual
bottleneck, quantify performance/accuracy trade-offs, and deliver
maintainable Python and C++ code with tests and documentation.

That is the core of practical AI model performance engineering.
