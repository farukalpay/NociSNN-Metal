# Hardware Feasibility Boundary

## Supported Path

The implemented Apple Silicon compute path uses:

- Apple's official Metal-cpp headers as the C++ host interface;
- MSL compute kernels compiled with Xcode's `metal` and `metallib` tools;
- `MTL::Buffer` resources created with `MTL::ResourceStorageModeShared`;
- explicit command-buffer completion before CPU reads from shared output memory.

This provides CPU/GPU shared-resource access through Metal's supported virtual-memory resource model. It does not expose physical unified-memory addresses.

## Non-Dependency Research Question

No production dependency is placed on a third-party DriverKit or kernel extension controlling Apple's integrated GPU, AMX units or physical UMA pointers. Such an interface is not part of the published Apple developer surface used here. A future feasibility investigation may document supported public APIs, entitlements and available device binding points, but it must not block or silently replace the Metal implementation.

## Verified Development Target

The functional GPU validation in this workspace runs on an Apple M4 Pro. M4 Max is reserved for an independent benchmark profile; the implementation does not claim M4 Max throughput until measured on that hardware.

## Linux CPU Deployment Target

The Turkish logic worker deliberately uses the portable C++ reference model
with `NOCI_BUILD_METAL=OFF`. Its external inference process is Ollama serving
`ogulcanaydogan/Turkish-LLM-7B-Instruct-GGUF:Q4_K_M` on a Debian x86-64 VPS.
The configured VPS has 7.8 GiB RAM and four vCPUs, so deployment uses one
loaded model, one concurrent request, a small context window and swap as an
out-of-memory safety margin. Other application workloads may be suspended when
resident memory measurements show pressure during continuous inference.
