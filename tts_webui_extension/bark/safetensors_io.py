"""
Safetensors helpers shared by the Bark loaders and ``scripts/convert_to_safetensors.py``.

This module has no dependency on ``bark`` or ``bark_hubert_quantizer``: only
torch, safetensors, huggingface_hub (lazily) and the standard library.

Everything that names a Hugging Face repo lives in the constants right below,
so changing where the converted weights are published is a one-line edit.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants: where the safetensors copies live
# --------------------------------------------------------------------------- #

# Original (pickle) repos.
BARK_ORIGINAL_REPO = "suno/bark"
VOICE_CLONING_ORIGINAL_REPO = "GitMylo/bark-voice-cloning"

# Converted repos, written by scripts/convert_to_safetensors.py ("sidecar" layout:
# <stem>.safetensors + <stem>.json next to it, <stem> = original file name
# without extension, e.g. text_2.safetensors / text_2.json).
BARK_SAFETENSORS_REPO = "rsxdalv/bark-safetensors"
VOICE_CLONING_SAFETENSORS_REPO = "rsxdalv/bark-voice-cloning-safetensors"

# Already-published safetensors of the same Bark weights ("suno" layout:
# big/text.safetensors + big/text_model_config.json, small/... for the small
# models; the same layout ``model_loader/loader.py`` reads). Verified
# bit-identical to suno/bark text.pt/coarse.pt/fine.pt/text_2.pt/coarse_2.pt/fine_2.pt
# (modulo the "_orig_mod." key prefix and tied fine-model embeddings, which the
# loaders below handle).
BARK_SUNO_LAYOUT_REPO = "rsxdalv/suno"

LAYOUT_SIDECAR = "sidecar"
LAYOUT_SUNO = "suno"

# Tried in this order; the first one that can be read wins.
BARK_SAFETENSORS_SOURCES: List[Tuple[str, str]] = [
    (BARK_SUNO_LAYOUT_REPO, LAYOUT_SUNO),
    (BARK_SAFETENSORS_REPO, LAYOUT_SIDECAR),
]
VOICE_CLONING_SAFETENSORS_SOURCES: List[Tuple[str, str]] = [
    (VOICE_CLONING_SAFETENSORS_REPO, LAYOUT_SIDECAR),
]

# Quantizer files of GitMylo/bark-voice-cloning that the extension offers (page.json).
VOICE_CLONING_FILES = (
    "quantifier_hubert_base_ls960.pth",
    "quantifier_hubert_base_ls960_14.pth",
    "quantifier_V1_hubert_base_ls960_23.pth",
)

# Where bark_hubert_quantizer.HuBERTManager keeps its files (relative to the cwd).
VOICE_CLONING_LOCAL_DIR = os.path.join("data", "models", "hubert")

# Set to 0/false/off to skip safetensors entirely and use the original pickles.
ENV_DISABLE = "BARK_SAFETENSORS"

SIDECAR_FORMAT = "bark-safetensors-sidecar"
SIDECAR_FORMAT_VERSION = 1


def safetensors_enabled() -> bool:
    return os.environ.get(ENV_DISABLE, "1").strip().lower() not in ("0", "false", "off", "no")


# --------------------------------------------------------------------------- #
# Lossless JSON for the non-tensor entries of a checkpoint
# --------------------------------------------------------------------------- #

_MARKERS = ("__tuple__", "__numpy__", "__tensor__")


def encode_entry(obj: Any, path: str = "") -> Any:
    """Turn a checkpoint entry into JSON-compatible data without losing information.

    Raises ``TypeError`` for anything that cannot be represented exactly
    (e.g. tensors with more than one element, arbitrary objects); the converter
    reports that instead of silently mangling the value.
    """
    import numpy as np
    import torch

    if isinstance(obj, np.generic):  # before float/int: np.float64 subclasses float
        return {"__numpy__": obj.dtype.name, "value": obj.item()}
    if obj is None or type(obj) in (bool, str, int, float):
        return obj
    if isinstance(obj, torch.Tensor):
        if obj.ndim != 0:
            raise TypeError(f"{path or '<root>'}: tensor with shape {tuple(obj.shape)} cannot go into JSON")
        return {"__tensor__": str(obj.dtype).replace("torch.", ""), "value": obj.item()}
    if isinstance(obj, tuple):
        return {"__tuple__": [encode_entry(v, f"{path}[{i}]") for i, v in enumerate(obj)]}
    if isinstance(obj, list):
        return [encode_entry(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"{path or '<root>'}: non-string key {k!r} ({type(k).__name__})")
            out[k] = encode_entry(v, f"{path}.{k}" if path else k)
        if len(out) == 1 and next(iter(out)) in _MARKERS:
            raise TypeError(f"{path or '<root>'}: dict collides with a reserved marker key")
        return out
    raise TypeError(f"{path or '<root>'}: cannot store {type(obj).__name__} in JSON losslessly")


def _decode_hook(d: Dict[str, Any]) -> Any:
    if len(d) == 1 and "__tuple__" in d:
        return tuple(d["__tuple__"])
    if len(d) == 2 and "__numpy__" in d and "value" in d:
        import numpy as np

        return np.dtype(d["__numpy__"]).type(d["value"])
    if len(d) == 2 and "__tensor__" in d and "value" in d:
        import torch

        return torch.tensor(d["value"], dtype=getattr(torch, d["__tensor__"]))
    return d


def decode_entry(obj: Any) -> Any:
    """Inverse of :func:`encode_entry` for data that was already parsed by ``json``."""
    return json.loads(json.dumps(obj), object_hook=_decode_hook)


def entries_equal(a: Any, b: Any) -> bool:
    """Structural equality that also checks types (np.float64 != float, tuple != list)."""
    import numpy as np
    import torch

    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(entries_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(entries_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, (float, np.floating)):
        return bool(a == b) or (a != a and b != b)  # NaN == NaN here
    return bool(a == b)


def write_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
        f.write("\n")


# --------------------------------------------------------------------------- #
# Reading a converted pair
# --------------------------------------------------------------------------- #


@dataclass
class LoadedSafetensors:
    """Result of reading a converted weights file plus its JSON metadata."""

    state_dict: Dict[str, Any]
    entries: Dict[str, Any]  # decoded non-tensor entries ("model_args", "best_val_loss", ...)
    zip_info: Optional[Dict[str, Any]]  # contents of the pickle zip's ".info" member, if any
    origin: str  # human readable: where it came from


def read_sidecar(weights_path: str, json_path: str, device: str = "cpu") -> LoadedSafetensors:
    from safetensors.torch import load_file

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != SIDECAR_FORMAT or meta.get("format_version") != SIDECAR_FORMAT_VERSION:
        raise ValueError(f"{json_path}: unsupported sidecar format {meta.get('format')!r} v{meta.get('format_version')!r}")
    state_dict = load_file(weights_path, device=device)
    return LoadedSafetensors(
        state_dict=state_dict,
        entries=decode_entry(meta.get("entries") or {}),
        zip_info=meta.get("zip_info"),
        origin=weights_path,
    )


def read_suno_layout(weights_path: str, json_path: str, device: str = "cpu") -> LoadedSafetensors:
    """Read ``rsxdalv/suno`` style ``<type>.safetensors`` + ``<type>_model_config.json``."""
    from safetensors.torch import load_file

    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dtype = cfg.get("torch_dtype", "float32")
    if dtype != "float32":
        # The bf16 variants are a different (lossy) conversion; never mistake them for the originals.
        raise ValueError(f"{json_path}: torch_dtype={dtype!r}, expected float32")
    entries = {"model_args": cfg["model_config"], "best_val_loss": cfg.get("best_val_loss")}
    return LoadedSafetensors(
        state_dict=load_file(weights_path, device=device),
        entries=entries,
        zip_info=None,
        origin=weights_path,
    )


# --------------------------------------------------------------------------- #
# Fetching from the Hub (with graceful failure)
# --------------------------------------------------------------------------- #

_failed: set = set()  # (repo_id, filename) that could not be fetched in this process


def _resolve_file(repo_id: str, filename: str, local_dir: str) -> Optional[str]:
    """Return a local path for ``repo_id/filename`` under ``local_dir`` or ``None``.

    A file that is already on disk is used without touching the network, which
    keeps offline use working. ``hf_hub_download`` honours ``HF_HUB_OFFLINE``.
    """
    local_path = os.path.join(local_dir, *filename.split("/"))
    if os.path.isfile(local_path):
        return local_path
    key = (repo_id, filename)
    if key in _failed:
        return None
    try:
        from huggingface_hub import hf_hub_download

        os.makedirs(local_dir, exist_ok=True)
        return hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)
    except Exception as e:  # missing repo/file, offline, auth, DNS, proxy... all mean "use the fallback"
        _failed.add(key)
        logger.info("safetensors source %s/%s not available (%s: %s)", repo_id, filename, type(e).__name__, str(e)[:200])
        return None


def _candidate_files(layout: str, stem: str, suno_dir: Optional[str], suno_type: Optional[str]) -> Optional[Tuple[str, str]]:
    if layout == LAYOUT_SIDECAR:
        return f"{stem}.safetensors", f"{stem}.json"
    if layout == LAYOUT_SUNO:
        if suno_dir is None or suno_type is None:
            return None
        return f"{suno_dir}/{suno_type}.safetensors", f"{suno_dir}/{suno_type}_model_config.json"
    raise ValueError(layout)


def fetch_and_read(
    sources: List[Tuple[str, str]],
    stem: str,
    local_dir: str,
    device: str = "cpu",
    suno_dir: Optional[str] = None,
    suno_type: Optional[str] = None,
) -> Optional[LoadedSafetensors]:
    """Try each source in order; return the first that downloads and parses, else ``None``.

    Never raises for "not there / no network / bad file": the caller falls back
    to the original pickle.
    """
    if not safetensors_enabled():
        return None
    for repo_id, layout in sources:
        names = _candidate_files(layout, stem, suno_dir, suno_type)
        if names is None:
            continue
        w_name, j_name = names
        try:
            w = _resolve_file(repo_id, w_name, local_dir)
            j = _resolve_file(repo_id, j_name, local_dir) if w else None
            if not (w and j):
                continue
            reader = read_sidecar if layout == LAYOUT_SIDECAR else read_suno_layout
            loaded = reader(w, j, device=device)
            loaded.origin = f"{repo_id}:{w_name}"
            return loaded
        except Exception as e:
            logger.warning("Ignoring unusable safetensors copy from %s (%s: %s)", repo_id, type(e).__name__, e)
    return None
