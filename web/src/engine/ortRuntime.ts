/**
 * ONNX Runtime Web (WebGPU + WASM SIMD) session factory for clinical SOTA models.
 */
import * as ort from "onnxruntime-web/webgpu";

export type OrtBackendPref = "auto" | "webgpu" | "wasm";

let envConfigured = false;

function configureOrtEnv(): void {
  if (envConfigured) return;
  envConfigured = true;
  // Load ORT WASM/JSEP runtime binaries from jsDelivr CDN matching installed package version
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  ort.env.wasm.numThreads =
    typeof crossOriginIsolated !== "undefined" && crossOriginIsolated
      ? Math.min(navigator.hardwareConcurrency || 4, 4)
      : 1;
  ort.env.logLevel = "error";
}

export async function createClinicalOrtSession(
  modelBytes: Uint8Array,
  pref: OrtBackendPref = "auto"
): Promise<{ session: ort.InferenceSession; provider: "WebGPU" | "WASM SIMD" }> {
  configureOrtEnv();

  const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
  if (pref !== "wasm" && hasWebGpu) {
    try {
      const adapter = await (
        navigator as Navigator & {
          gpu: { requestAdapter(opts?: { powerPreference?: string }): Promise<unknown> };
        }
      ).gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        const session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        return { session, provider: "WebGPU" };
      }
    } catch (err) {
      if (pref === "webgpu") throw err;
      // Fall back cleanly to WASM SIMD when a mobile/older GPU rejects an operator
      console.warn("[PosturePerfect] WebGPU session fallback to WASM:", err);
    }
  }

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { session, provider: "WASM SIMD" };
}

export { ort };
