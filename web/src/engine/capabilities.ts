export interface HardwareCapabilities {
  webgpu: boolean;
  webgpuAdapter: string | null;
  webgl2: boolean;
  gpuName: string | null;
  wasmSimd: boolean;
  preferredDelegate: "GPU" | "CPU";
  summary: string;
}

function checkWasmSimd(): boolean {
  try {
    // Minimal valid WASM module containing a v128.const SIMD instruction
    const simdProbe = new Uint8Array([
      0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1,
      8, 0, 65, 0, 253, 15, 253, 98, 11,
    ]);
    return WebAssembly.validate(simdProbe);
  } catch {
    return false;
  }
}

export async function detectHardwareCapabilities(): Promise<HardwareCapabilities> {
  const wasmSimd = checkWasmSimd();
  let webgl2 = false;
  let webglRenderer: string | null = null;
  try {
    const c = document.createElement("canvas");
    const gl = c.getContext("webgl2");
    if (gl) {
      webgl2 = true;
      const dbg = gl.getExtension("WEBGL_debug_renderer_info");
      if (dbg) {
        const raw = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
        if (typeof raw === "string" && raw.trim()) {
          // Strip ANGLE (...) wrapper for cleaner clinical GPU display
          const m = raw.match(/ANGLE\s*\([^,]+,\s*([^,()]+)/i);
          webglRenderer = (m ? m[1] : raw).replace(/Direct3D.*|OpenGL.*|Vulkan.*/i, "").trim();
        }
      }
    }
  } catch {
    webgl2 = false;
  }

  let webgpu = false;
  let webgpuAdapter: string | null = null;
  const nav = navigator as Navigator & {
    gpu?: {
      requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
        info?: { vendor?: string; architecture?: string; description?: string };
      } | null>;
    };
  };
  if (nav.gpu) {
    try {
      const adapter = await nav.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        webgpu = true;
        const info = adapter.info;
        webgpuAdapter =
          info?.description ||
          [info?.vendor, info?.architecture].filter(Boolean).join(" ") ||
          "WebGPU Ready";
      }
    } catch {
      webgpu = false;
    }
  }

  const gpuName =
    (webgpuAdapter && webgpuAdapter !== "WebGPU Ready" ? webgpuAdapter : null) ||
    webglRenderer ||
    (webgpu ? "WebGPU Adapter" : webgl2 ? "WebGL2 GPU" : "CPU / WASM");

  const preferredDelegate: "GPU" | "CPU" = webgpu || webgl2 ? "GPU" : "CPU";
  const parts: string[] = [];
  if (webgpu) parts.push(`WebGPU${gpuName ? ` (${gpuName})` : ""}`);
  else if (webgl2) parts.push(`WebGL2${webglRenderer ? ` (${webglRenderer})` : " GPU"}`);
  if (wasmSimd) parts.push("WASM SIMD");
  if (parts.length === 0) parts.push("WASM CPU");

  return {
    webgpu,
    webgpuAdapter,
    webgl2,
    gpuName,
    wasmSimd,
    preferredDelegate,
    summary: parts.join(" · "),
  };
}
