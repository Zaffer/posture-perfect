/**
 * Persistent browser model store for large clinical ONNX models (5 MB - 250 MB).
 *
 * Resolution order:
 *  1. Origin Private File System (OPFS) persistent cache (survives page reloads & works offline)
 *  2. Configured Model Base URL (defaults to "./models/", or user-provided CDN / clinic LAN URL)
 *
 * Users on static hosts without large model blobs (e.g. GitHub Pages) can either set a Model Base URL
 * or select their exported .onnx files once via the UI — saved permanently into OPFS.
 */

const BASE_URL_STORAGE_KEY = "pp_model_base_url";
export const DEFAULT_CLOUD_CDN_BASE_URL = "https://pub-bbc2da3e99034a669fc0db56fb347d8c.r2.dev/";

export interface ModelSpec {
  id: "nlf" | "spinepose" | "spinepose_lifter" | "bioskel";
  filename: string;
  label: string;
  approxMb: number;
  fallbackUrls?: string[];
}

export const CLINICAL_MODELS: Record<ModelSpec["id"], ModelSpec> = {
  nlf: {
    id: "nlf",
    filename: "nlf_l_clinical_117_fp16.onnx",
    label: "NLF-L Clinical 117-Marker (FP16)",
    approxMb: 226,
    fallbackUrls: [`${DEFAULT_CLOUD_CDN_BASE_URL}nlf_l_clinical_117_fp16.onnx`],
  },
  spinepose: {
    id: "spinepose",
    filename: "spinepose_l_fp16.onnx",
    label: "DFKI SpinePose-L 2.1 (FP16)",
    approxMb: 55,
    fallbackUrls: [
      `${DEFAULT_CLOUD_CDN_BASE_URL}spinepose_l_fp16.onnx`,
      "https://huggingface.co/dfki-av/spinepose/resolve/main/spinepose-l_32xb256-10e_simspine-256x192.onnx",
    ],
  },
  spinepose_lifter: {
    id: "spinepose_lifter",
    filename: "spinepose_lifter_fp16.onnx",
    label: "SpinePose 3D Lifter (FP16)",
    approxMb: 5,
    fallbackUrls: [
      `${DEFAULT_CLOUD_CDN_BASE_URL}spinepose_lifter_fp16.onnx`,
      "https://huggingface.co/dfki-av/spinepose/resolve/main/simspine/3d/onnx/spinepose_lifter_8xb256-90e_simspine-37x2.onnx",
    ],
  },
  bioskel: {
    id: "bioskel",
    filename: "bioskel_46dof.onnx",
    label: "v5.0 BioSKEL-Net 46-DOF OpenSim",
    approxMb: 2,
  },
};

export function getModelBaseUrl(): string {
  try {
    const saved = localStorage.getItem(BASE_URL_STORAGE_KEY)?.trim();
    if (saved) return saved.endsWith("/") ? saved : `${saved}/`;
  } catch {
    // Ignore storage errors
  }
  return "./models/";
}

export function setModelBaseUrl(url: string): void {
  try {
    const clean = url.trim();
    if (!clean || clean === "./models" || clean === "./models/") {
      localStorage.removeItem(BASE_URL_STORAGE_KEY);
    } else {
      localStorage.setItem(BASE_URL_STORAGE_KEY, clean.endsWith("/") ? clean : `${clean}/`);
    }
  } catch {
    // Ignore storage errors
  }
}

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

export async function importLocalModelFile(file: File): Promise<{ matchedId: ModelSpec["id"] | null; filename: string; sizeMb: number }> {
  const lower = file.name.toLowerCase();
  let matched: ModelSpec | null = null;
  if (lower.includes("nlf")) matched = CLINICAL_MODELS.nlf;
  else if (lower.includes("bioskel")) matched = CLINICAL_MODELS.bioskel;
  else if (lower.includes("lifter")) matched = CLINICAL_MODELS.spinepose_lifter;
  else if (lower.includes("spinepose")) matched = CLINICAL_MODELS.spinepose;

  const targetName = matched ? matched.filename : file.name;
  const bytes = new Uint8Array(await file.arrayBuffer());
  const ok = await writeModelBytesToOPFS(targetName, bytes);
  if (!ok) {
    throw new Error("Browser OPFS storage is unavailable or full.");
  }
  return {
    matchedId: matched?.id ?? null,
    filename: targetName,
    sizeMb: bytes.byteLength / 1e6,
  };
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

  // 1. Check OPFS persistent cache first
  onProgress?.(`Checking browser cache for ${spec.label}...`);
  const cached = await readModelFromOPFS(spec.filename);
  if (cached) {
    onProgress?.(`Loaded ${spec.label} from local browser cache (${(cached.byteLength / 1e6).toFixed(1)} MB)`, 100);
    return cached;
  }

  // 2. Fetch from configured base URL, falling back to Cloudflare R2 / upstream Hugging Face CDN
  const primaryUrl = `${getModelBaseUrl()}${spec.filename}`;
  const candidateUrls = [primaryUrl, ...(spec.fallbackUrls ?? [])].filter(
    (u, idx, arr) => arr.indexOf(u) === idx
  );

  let resp: Response | null = null;
  let activeUrl = primaryUrl;
  let lastStatus = 0;

  for (const url of candidateUrls) {
    activeUrl = url;
    const isR2 = url.startsWith(DEFAULT_CLOUD_CDN_BASE_URL);
    const isHf = url.includes("huggingface.co");
    onProgress?.(
      isR2
        ? `Downloading ${spec.label} (~${spec.approxMb} MB) from Cloudflare R2...`
        : isHf
          ? `Downloading ${spec.label} from Hugging Face CDN...`
          : `Downloading ${spec.label} (~${spec.approxMb} MB)...`,
      0
    );
    try {
      const r = await fetch(url);
      const ct = r.headers.get("content-type") ?? "";
      if (r.ok && !ct.includes("text/html")) {
        resp = r;
        break;
      }
      lastStatus = r.status;
    } catch {
      lastStatus = 0;
    }
  }

  if (!resp) {
    throw new Error(
      `Model file "${spec.filename}" not found at ${activeUrl}${lastStatus ? ` (HTTP ${lastStatus})` : ""}. ` +
        `Export locally with "python scripts/export_web_models.py", set a Hugging Face Model Base URL, ` +
        `or import the .onnx file once in Clinical Settings -> Local ONNX Model Pack.`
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

  // Persist to OPFS so subsequent sessions open instantaneously offline
  onProgress?.(`Caching ${spec.label} in browser storage...`, 99);
  await writeModelBytesToOPFS(spec.filename, merged);
  onProgress?.(`Ready: ${spec.label}`, 100);
  return merged;
}
