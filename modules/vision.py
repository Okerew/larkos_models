"""Vision organ for Larkos - frozen CLIP-class encoding + sidecar index.

Implements VISION_PLAN.md phases 0-2 (implemented 2026-12, per
Witold's green light; Phase 3 deliberately NOT touched). Design rules
honored from the plan:

- Perception never trains. encode_image is one frozen-encoder forward
  pass on CPU plus a sidecar write - the same cost class as
  larkos_memorize. No gradient, no weight movement, ever.
- The caption travels the PROVEN text path: the service memorizes the
  caption (C-side tier entry + journal text + MiniLM embedding + the
  288-d fold), so text recall over images needs no new machinery.
- Image geometry lives here: a {sha256 -> CLIP vector} sidecar joined
  to C-side memory entries by the memorize step key. Cross-modal
  text->image search rides CLIP's own text tower; every CLIP
  comparison stays in CLIP space.
- The journal JSON stays text-shaped; image vectors never enter it.
- Fully additive: nothing existing imports this module at import
  time; the only hooks are LarkosService.vision() and /vision, and
  the CLIP model itself loads lazily on first use.
"""

import base64
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

_VISION_DIR = Path(os.environ.get("LARKOS_VISION_DIR", "data/vision"))

_MODEL_NAME = os.environ.get("LARKOS_VISION_MODEL", "ViT-B-32")
_MODEL_PRETRAINED = os.environ.get(
    "LARKOS_VISION_PRETRAINED", "openai"
)

# Phase 0 captioner: the upstream vision-capable model. ":batch"
# variants route to a batch queue; strip that suffix for the
# interactive model by default (captioning needs a live response).
_UPSTREAM_DEFAULT = "z-ai/glm-5.3-flash:batch"
_CAPTION_MODEL = os.environ.get(
    "LARKOS_VISION_CAPTION_MODEL",
    os.environ.get(
        "LARKOS_FRONTEND_MODEL", _UPSTREAM_DEFAULT
    ).removesuffix(":batch"),
)
_CAPTION_PROMPT = (
    "Describe this image in one dense factual sentence: subject, "
    "setting, notable details, any visible text. No preamble, "
    "no commentary - the sentence is stored verbatim as a memory."
)

_model_bundle = None  # lazy: (model, preprocess, tokenizer, device, torch)
_index_lock = threading.Lock()  # serializes sidecar index writes


def _load_dotenv() -> None:
    """larkos_api.py does not load .env; the captioner and the
    LARKOS_VISION_* knobs need OPENAI_API_KEY / base_url / model
    regardless of which process imports this module. Real
    environment always wins over file values."""
    # STRICT ALLOWLIST: .env also carries LARKOS_API_KEY, and
    # importing it here would silently flip larkos_api's auth
    # middleware from off to on for every existing client. The
    # vision organ may only ever introduce these variables.
    allow = {
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "LARKOS_FRONTEND_MODEL",
        "LARKOS_VISION_MODEL", "LARKOS_VISION_PRETRAINED",
        "LARKOS_VISION_DIR", "LARKOS_VISION_CAPTION_MODEL",
        "LARKOS_VISION_CAPTIONER",
    }
    for env_file in (Path(".env"), Path(__file__).resolve().parent.parent / ".env"):
        if not env_file.exists():
            continue
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in allow and v:
                os.environ.setdefault(k, v)
        break


_load_dotenv()


def _env_bool(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


def _bundle():
    """Lazy CLIP load: the API process must never pay this at import
    time, and a broken download must not take the service down."""
    global _model_bundle
    if _model_bundle is None:
        import open_clip
        import torch
        model, _, preprocess = open_clip.create_model_and_transforms(
            _MODEL_NAME, pretrained=_MODEL_PRETRAINED,
            force_quick_gelu=True,  # OpenAI checkpoints expect QuickGELU
        )
        tokenizer = open_clip.get_tokenizer(_MODEL_NAME)
        # Phase 1 decision (plan D5 default): CPU inference. The 4070
        # stays reserved for the Larkos stack; ViT-B/32 on CPU is
        # tens of ms per image, and perception must never compete
        # with the model for VRAM.
        model = model.eval().to("cpu")
        _model_bundle = (model, preprocess, tokenizer, "cpu", torch)
    return _model_bundle


def _load_pil(source):
    """-> (PIL.Image RGB, raw bytes). Accepts a path, an http(s) URL,
    a data: URL, or raw bytes."""
    from PIL import Image
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        return Image.open(io.BytesIO(raw)).convert("RGB"), raw
    s = str(source)
    if s.startswith("data:"):
        _, _, b64 = s.partition(",")
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB"), raw
    if s.startswith("http://") or s.startswith("https://"):
        import httpx
        r = httpx.get(s, timeout=30.0, follow_redirects=True)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB"), r.content
    raw = Path(s).read_bytes()
    return Image.open(io.BytesIO(raw)).convert("RGB"), raw


def _mime(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:2] == b"\xff\xd8":
        return "image/jpeg"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def encode_image(source) -> dict:
    """One frozen forward pass -> {vector, sha256, raw, width, height}.
    The vector is L2-normalized CLIP space; 'raw' lets the caller
    keep a stable local copy without a second fetch."""
    model, preprocess, _, device, torch = _bundle()
    img, raw = _load_pil(source)
    with torch.no_grad():
        t = preprocess(img).unsqueeze(0).to(device)
        v = model.encode_image(t)[0]
    v = (v / v.norm().clamp_min(1e-6)).cpu().numpy().astype(np.float32)
    return {
        "vector": v,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "raw": raw,
        "width": int(img.width),
        "height": int(img.height),
    }


def encode_text(text) -> np.ndarray:
    """CLIP text tower - the cross-modal probe direction. Same space
    as encode_image vectors, so text can find images."""
    model, _, tokenizer, device, torch = _bundle()
    with torch.no_grad():
        toks = tokenizer([str(text)]).to(device)
        v = model.encode_text(toks)[0]
    v = (v / v.norm().clamp_min(1e-6)).cpu().numpy().astype(np.float32)
    return v


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 1e-8 else 0.0


class VisionIndex:
    """Sidecar index: {sha256 -> meta} JSON + row-aligned vectors.npy.

    Rewrites are atomic (tmp file + rename), so a killed process can
    never truncate the index. Vector dims are guarded: an encoder
    swap raises instead of silently corrupting the geometry.
    """

    def __init__(self, directory=None):
        self.dir = Path(directory) if directory else _VISION_DIR
        self.index_file = self.dir / "index.json"
        self.vectors_file = self.dir / "vectors.npy"
        self.images_dir = self.dir / "images"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._meta: dict[str, dict] = {}
        self._order: list[str] = []
        self._vecs = np.zeros((0, 1), dtype=np.float32)
        self._load()

    def _load(self):
        if self.index_file.exists():
            try:
                data = json.loads(self.index_file.read_text())
                self._meta = dict(data.get("images", {}))
                self._order = list(data.get("order", []))
            except (json.JSONDecodeError, OSError):
                pass
        if self.vectors_file.exists():
            try:
                arr = np.load(self.vectors_file)
                if arr.ndim == 2:
                    self._vecs = arr.astype(np.float32)
            except (OSError, ValueError):
                pass
        # repair: order longer than stored rows -> trust the rows;
        # orphan meta keys would make remove() crash on _order.index
        n = min(self._vecs.shape[0], len(self._order))
        self._order = self._order[:n]
        self._vecs = self._vecs[:n]
        keep = set(self._order)
        self._meta = {
            s: m for s, m in self._meta.items() if s in keep
        }

    def _save(self):
        tmp = self.index_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {"images": self._meta, "order": self._order}, indent=1,
        ))
        tmp.replace(self.index_file)
        vtmp = self.vectors_file.with_suffix(".tmp")
        with open(vtmp, "wb") as fh:
            np.save(fh, self._vecs)
        vtmp.replace(self.vectors_file)

    def has(self, sha: str) -> bool:
        return sha in self._meta

    def meta(self, sha: str) -> dict | None:
        return self._meta.get(sha)

    def count(self) -> int:
        return len(self._order)

    def add(self, sha: str, vector, meta: dict) -> bool:
        if sha in self._meta:
            return False  # raced duplicate: the first capture wins
        v = np.asarray(vector, dtype=np.float32).ravel()
        if self._vecs.shape[0] and v.shape[0] != self._vecs.shape[1]:
            raise ValueError(
                f"vector dim {v.shape[0]} != index dim "
                f"{self._vecs.shape[1]}; restore LARKOS_VISION_MODEL "
                "or rebuild the index"
            )
        self._meta[sha] = meta
        self._order.append(sha)
        self._vecs = (
            v[None, :].copy() if self._vecs.shape[0] == 0
            else np.vstack([self._vecs, v[None, :]])
        )
        self._save()
        return True

    def remove(self, sha: str) -> bool:
        """Drop one image row (sidecar only - the C-side memory entry
        and the journal text are a separate, deliberate deletion)."""
        if sha not in self._meta:
            return False
        pos = self._order.index(sha)
        self._order.pop(pos)
        if self._vecs.shape[0]:
            self._vecs = np.delete(self._vecs, pos, axis=0)
        self._meta.pop(sha, None)
        self._save()
        return True

    def set_vector(self, sha: str, vector) -> bool:
        """Same-slot re-encode after an encoder change (mirrors the
        memory-reencode philosophy: geometry is rewritten, rank is
        not inherited)."""
        if sha not in self._meta:
            return False
        v = np.asarray(vector, dtype=np.float32).ravel()
        if self._vecs.shape[0] and v.shape[0] != self._vecs.shape[1]:
            raise ValueError("vector dim mismatch on reencode")
        self._vecs[self._order.index(sha)] = v
        self._save()
        return True

    def top(self, query_vec, k: int = 5, tag: str | None = None) -> list:
        if self._vecs.shape[0] == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        qn = float(np.linalg.norm(q))
        if qn < 1e-8:
            return []
        q = q / qn
        sims = self._vecs @ q
        order = np.argsort(-sims)
        out = []
        for i in order:
            sha = self._order[int(i)]
            m = self._meta.get(sha, {})
            if tag and m.get("tag") != tag:
                continue
            out.append({
                "sha256": sha,
                "similarity": round(float(sims[int(i)]), 4),
                **{kk: m.get(kk) for kk in
                   ("step", "path", "caption", "tag", "time")},
            })
            if len(out) >= max(1, int(k)):
                break
        return out


_index: VisionIndex | None = None


def get_index(directory=None) -> VisionIndex:
    global _index
    target = Path(directory) if directory else _VISION_DIR
    if _index is None or _index.dir != target:
        _index = VisionIndex(target)
    return _index


def caption_image(image_bytes: bytes, prompt: str | None = None) -> dict:
    """Upstream vision caption (Phase 0 captioner). Never raises:
    on failure callers degrade to an uncaptioned entry."""
    try:
        from openai import OpenAI
        client = OpenAI(
            base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://openrouter.ai/api/v1"
            ),
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            timeout=90.0,
        )
        b64 = base64.b64encode(image_bytes).decode()
        r = client.chat.completions.create(
            model=_CAPTION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": prompt or _CAPTION_PROMPT},
                    {"type": "image_url",
                     "image_url": {
                         "url": (
                             f"data:{_mime(image_bytes)};"
                             f"base64,{b64}"
                         ),
                     }},
                ],
            }],
            max_tokens=300,
        )
        text = (r.choices[0].message.content or "").strip()
        if not text:
            return {"error": "empty caption from upstream"}
        return {"caption": text, "model": _CAPTION_MODEL}
    except Exception as e:  # noqa: BLE001 - degrade, never crash
        return {"error": f"{type(e).__name__}: {e}"}


def capture(
    memorize_fn,
    source,
    caption: str | None = None,
    tag: str | None = None,
    do_caption: bool = True,
    directory=None,
) -> dict:
    """Full Phase-0 capture: encode -> dedupe by sha256 -> stable
    local copy -> caption (auto or given) -> memorize(caption) on the
    PROVEN text path -> sidecar add joined by the memorize step."""
    enc = encode_image(source)
    sha = enc["sha256"]
    idx = get_index(directory)
    with _index_lock:
        if idx.has(sha):
            return {"status": "duplicate", "sha256": sha,
                    **(idx.meta(sha) or {})}
        idx.images_dir.mkdir(parents=True, exist_ok=True)
        ext = _mime(enc["raw"]).split("/")[-1].replace("jpeg", "jpg")
        stored = idx.images_dir / f"{sha[:16]}.{ext}"
        stored.write_bytes(enc["raw"])

    note = ""
    if not caption and do_caption and _env_bool(
        "LARKOS_VISION_CAPTIONER", True
    ):
        cres = caption_image(enc["raw"])
        if cres.get("caption"):
            caption = cres["caption"]
            note = f"auto-caption via {cres.get('model')}"
        elif cres.get("error"):
            note = f"captioner failed: {cres['error']}"
    if not caption:
        caption = f"uncaptioned image {sha[:12]}"

    mem = memorize_fn(caption)  # C-side entry + journal text + MiniLM
    step = mem.get("step") if isinstance(mem, dict) else None
    meta = {
        "step": step,
        "path": str(stored),
        "caption": caption,
        "tag": tag,
        "time": time.time(),
        "model": f"{_MODEL_NAME}/{_MODEL_PRETRAINED}",
        "width": enc["width"],
        "height": enc["height"],
    }
    with _index_lock:
        added = idx.add(sha, enc["vector"], meta)
    return {
        "status": "captured" if added else "raced_duplicate",
        "sha256": sha,
        "step": step,
        "caption": caption,
        "auto_caption": note,
        "path": str(stored),
        "similarity_self": 1.0,
    }


def recall(
    query: str | None = None,
    image_source=None,
    top_k: int = 5,
    tag: str | None = None,
    directory=None,
    journal_get=None,
) -> dict:
    """Phase-2 dual-encoder recall: by='text' probes CLIP's text
    tower (cross-modal text->image); by='image' re-encodes a query
    image (same-modality). Hits carry the journaled caption text via
    the step-key join."""
    idx = get_index(directory)
    if image_source is not None:
        enc = encode_image(image_source)
        qvec, mode = enc["vector"], "image"
    elif query:
        qvec, mode = encode_text(query), "text"
    else:
        return {"error": "need query (text) or image source"}
    hits = idx.top(qvec, k=top_k, tag=tag)
    if journal_get is not None:
        for h in hits:
            if h.get("step") is None:
                continue
            t = journal_get(h["step"])
            if t:
                h["journal_text"] = t
    return {"mode": mode, "indexed": idx.count(), "hits": hits}


def status(directory=None) -> dict:
    idx = get_index(directory)
    return {
        "model": f"{_MODEL_NAME}/{_MODEL_PRETRAINED}",
        "model_loaded": _model_bundle is not None,
        "indexed_images": idx.count(),
        "index_dir": str(idx.dir),
        "captioner": _CAPTION_MODEL if _env_bool(
            "LARKOS_VISION_CAPTIONER", True
        ) else None,
        "captioner_enabled": _env_bool(
            "LARKOS_VISION_CAPTIONER", True
        ),
    }


def forget_image(sha: str, directory=None) -> dict:
    idx = get_index(directory)
    with _index_lock:
        ok = idx.remove(str(sha))
    if not ok:
        return {"error": f"sha256 {str(sha)[:12]} not in index"}
    return {
        "status": "forgotten",
        "sha256": str(sha),
        "note": "sidecar row removed; the C-side memory entry and "
                "journal text are untouched - delete the memorized "
                "caption via memory_remove if desired",
    }


def reindex(directory=None) -> dict:
    """Re-encode every stored copy with the CURRENT encoder (after a
    model swap). Captions, memory entries and step joins survive;
    only geometry is rewritten."""
    idx = get_index(directory)
    fixed, missing = 0, 0
    with _index_lock:
        for sha in list(idx._order):
            m = idx.meta(sha) or {}
            p = m.get("path")
            if not p or not Path(p).exists():
                missing += 1
                continue
            try:
                enc = encode_image(str(p))
            except Exception:
                missing += 1
                continue
            idx.set_vector(sha, enc["vector"])
            fixed += 1
    return {"status": "reindexed", "reencoded": fixed,
            "missing_or_failed": missing, "indexed": idx.count()}


if __name__ == "__main__":
    import sys
    paths = sys.argv[1:]
    if not paths:
        print("usage: vision.py IMG [IMG...] (prints vectors + "
              "pairwise cosine)")
        sys.exit(0)
    vecs = []
    for p in paths:
        r = encode_image(p)
        vecs.append(r["vector"])
        print(f"{p}: sha={r['sha256'][:12]} "
              f"{r['width']}x{r['height']} "
              f"dim={len(r['vector'])} "
              f"head={np.round(r['vector'][:4], 4).tolist()}")
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            print(f"cosine({paths[i]}, {paths[j]}) = "
                  f"{cosine(vecs[i], vecs[j]):.4f}")
    probe = encode_text("a photo of a cat")
    print(f"text probe 'a photo of a cat' vs each image: "
          f"{[round(cosine(probe, v), 4) for v in vecs]}")
