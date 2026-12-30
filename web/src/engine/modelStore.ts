/**
 * Production browser model store with persistent offline caching (OPFS).
 *
 * Models download automatically on first use with streaming progress and are cached
 * persistently on the user's device for instant offline launches on repeat visits.
 */

const MODEL_CDN_BASE_URL = "https://pub-bbc2da3e99034a669fc0db56fb347d8c.r2.dev/";

export interface ModelSpec {
  id: "nlf" | "spinepose" | "spinepose_lifter" | "bioskel";
  filename: string;
  label: string;
  approxMb: number;
  url: string;
}

export const CLINICAL_MODELS: Record<ModelSpec["id"], ModelSpec> = {
  nlf: {
    id: "nlf",
    filename: "nlf_l_clinical_117_fp16.onnx",
    label: "NLF-L Clinical (117 Markers)",
    approxMb: 226,
    url: `${MODEL_CDN_BASE_URL}nlf_l_clinical_117_fp16.onnx`,
  },
  spinepose: {
    id: "spinepose",
    filename: "spinepose_l_fp16.onnx",
    label: "DFKI SpinePose-L 2.1",
    approxMb: 55,
    url: `${MODEL_CDN_BASE_URL}spinepose_l_fp16.onnx`,
  },
  spinepose_lifter: {
    id: "spinepose_lifter",
    filename: "spinepose_lifter_fp16.onnx",
    label: "SpinePose 3D Lifter",
    approxMb: 5,
    url: `${MODEL_CDN_BASE_URL}spinepose_lifter_fp16.onnx`,
  },
  bioskel: {
    id: "bioskel",
    filename: "bioskel_46dof.onnx",
    label: "BioSKEL-46DOF OpenSim",
    approxMb: 2,
    url: "./models/bioskel_46dof.onnx",
  },
};

async function getOpfsModelsDir(): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle("posture-perfect-models-v2", { create: true });
  } catch {
    return null;
  }
}

export async function readModelFromOPFS(filename: string): Promise<Uint8Array | null> {
  const dir = await getOpfsModelsDir();
  if (!dir) return null;
  try {
    const fh = await dir.getFileHandle(filename);
    const file = await fh.getFile();
    if (file.size < 1024) return null;
    return new Uint8Array(await file.arrayBuffer());
  } catch {
    return null;
  }
}

export async function writeModelBytesToOPFS(filename: string, bytes: Uint8Array): Promise<boolean> {
  const dir = await getOpfsModelsDir();
  if (!dir) return false;
  try {
    const fh = await dir.getFileHandle(filename, { create: true });
    const writable = await fh.createWritable();
    await writable.write(bytes as unknown as BufferSource);
    await writable.close();
    return true;
  } catch {
    return false;
  }
}

export async function getCachedModelSizes(): Promise<Record<ModelSpec["id"], number | null>> {
  const out: Record<ModelSpec["id"], number | null> = {
    nlf: null,
    spinepose: null,
    spinepose_lifter: null,
    bioskel: null,
  };
  const dir = await getOpfsModelsDir();
  if (!dir) return out;
  for (const spec of Object.values(CLINICAL_MODELS)) {
    try {
      const fh = await dir.getFileHandle(spec.filename);
      const file = await fh.getFile();
      if (file.size > 1024) out[spec.id] = file.size;
    } catch {
      // Not cached yet
    }
  }
  return out;
}

export async function clearCachedModels(): Promise<void> {
  const dir = await getOpfsModelsDir();
  if (!dir) return;
  for (const spec of Object.values(CLINICAL_MODELS)) {
    try {
      await dir.removeEntry(spec.filename);
    } catch {
      // Ignore missing entries
    }
  }
}

export async function loadModelBytes(
  id: ModelSpec["id"],
  onProgress?: (msg: string, pct?: number) => void
): Promise<Uint8Array> {
  const spec = CLINICAL_MODELS[id];

  // 1. Load instantaneously from offline device cache if already downloaded
  onProgress?.(`Loading ${spec.label}...`);
  const cached = await readModelFromOPFS(spec.filename);
  if (cached) {
    onProgress?.(`Loaded ${spec.label} from offline cache (${(cached.byteLength / 1e6).toFixed(1)} MB)`, 100);
    return cached;
  }

  // 2. Stream download on first use with live progress
  onProgress?.(`Downloading ${spec.label} (~${spec.approxMb} MB)...`, 0);
  let resp: Response;
  try {
    resp = await fetch(spec.url);
  } catch {
    throw new Error(
      `Could not download ${spec.label}. Please check your internet connection and try again.`
    );
  }

  const ct = resp.headers.get("content-type") ?? "";
  if (!resp.ok || ct.includes("text/html")) {
    throw new Error(
      `Could not download ${spec.label} (HTTP ${resp.status}). Please try again in a moment.`
    );
  }

  const total = Number(resp.headers.get("content-length") ?? 0);
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    void writeModelBytesToOPFS(spec.filename, buf);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  let lastReport = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.byteLength;
      const now = performance.now();
      if (now - lastReport > 120) {
        lastReport = now;
        const pct = total > 0 ? Math.min(99, Math.round((received / total) * 100)) : undefined;
        const mb = (received / 1e6).toFixed(1);
        const totMb = total > 0 ? ` / ${(total / 1e6).toFixed(0)} MB` : " MB";
        onProgress?.(`Downloading ${spec.label}: ${mb}${totMb}`, pct);
      }
    }
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  onProgress?.(`Saving ${spec.label} for offline use...`, 99);
  await writeModelBytesToOPFS(spec.filename, merged);
  onProgress?.(`Ready: ${spec.label}`, 100);
  return merged;
}
