#!/usr/bin/env python
"""
Convert pickle checkpoints (.pt / .pth / .bin) from a Hugging Face repo to
safetensors, losslessly, and optionally upload the result.

For every input file ``<stem>.<ext>`` it writes, into ``--out``:

    <stem>.safetensors   the weights, tensor for tensor, same keys/dtypes/values
    <stem>.json          everything else in the pickle (model_args, config,
                         best_val_loss, iter_num, a quantizer's ".info", ...)

The pickle is read with ``torch.load(weights_only=True)``, so no pickled code
runs. After writing, the script reloads both files and checks that every tensor
is bit-identical and every JSON entry decodes to exactly the original value;
on any mismatch the outputs are deleted and the exit code is non-zero.

Two kinds of input are detected automatically:

* checkpoint: a dict with the state dict under ``--weights-key`` (default
  ``model``), like Bark's text_2.pt / coarse_2.pt / fine_2.pt.
* state dict: a dict of tensors, like the voice-cloning quantizers.

Training-only entries listed in ``--drop`` (default: ``optimizer``, Adam state
that inference never reads, roughly 2x the weights) are NOT converted; their
names are recorded in the JSON under ``dropped_entries``.

Examples (see also the end of the README text this script uploads):

    python scripts/convert_to_safetensors.py suno/bark text_2.pt coarse_2.pt fine_2.pt \\
        --out out/bark --upload rsxdalv/bark-safetensors
    python scripts/convert_to_safetensors.py GitMylo/bark-voice-cloning \\
        quantifier_hubert_base_ls960.pth quantifier_hubert_base_ls960_14.pth \\
        quantifier_V1_hubert_base_ls960_23.pth \\
        --out out/vc --upload rsxdalv/bark-voice-cloning-safetensors

``--upload`` reads the token from the HF_TOKEN environment variable; the script
never asks for or stores one. Use the same ``--out`` directory for several runs
if you want one README that lists every file in the repo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tts_webui_extension.bark import safetensors_io as sio  # noqa: E402  (pure module, no bark import)


def _load_pickle(path: str, unsafe: bool):
    import numpy as np
    import torch

    if unsafe:
        return torch.load(path, map_location="cpu", weights_only=False)
    # Bark checkpoints hold best_val_loss as a numpy float64 scalar; allow exactly that.
    scalar = getattr(getattr(np, "_core", None) or np.core, "multiarray").scalar
    allow = [scalar, (scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allow += [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    try:
        with torch.serialization.safe_globals(allow):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        with torch.serialization.safe_globals(allow):
            return torch.load(path, map_location="cpu", weights_only=True)


def _zip_info(path: str) -> Optional[Dict[str, Any]]:
    """The ``<name>/.info`` JSON member that CustomTokenizer.save() appends to its .pth zip."""
    if not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as z:
        members = [n for n in z.namelist() if n.endswith("/.info")]
        return json.loads(z.read(members[0]).decode("utf-8")) if members else None


def _is_state_dict(obj: Any) -> bool:
    import torch

    return isinstance(obj, dict) and len(obj) > 0 and all(isinstance(v, torch.Tensor) for v in obj.values())


def _prepare_tensors(sd: Dict[str, Any]) -> Dict[str, Any]:
    """Contiguous CPU tensors; tensors that share storage are cloned (safetensors forbids sharing)."""
    out, seen = {}, set()
    for k, t in sd.items():
        t = t.detach().cpu()
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen or not t.is_contiguous():
            t = t.clone().contiguous()
        seen.add(ptr)
        out[k] = t
    return out


def convert_file(
    src_path: str,
    out_dir: str,
    repo_id: str,
    filename: str,
    weights_key: str = "model",
    drop: Tuple[str, ...] = ("optimizer",),
    unsafe: bool = False,
) -> Tuple[str, str]:
    import torch
    from safetensors.torch import load_file, save_file

    stem = os.path.splitext(os.path.basename(filename))[0]
    st_path = os.path.join(out_dir, f"{stem}.safetensors")
    js_path = os.path.join(out_dir, f"{stem}.json")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[{filename}] loading {src_path}")
    obj = _load_pickle(src_path, unsafe)
    if _is_state_dict(obj):
        kind, weights, rest = "state_dict", obj, {}
    elif isinstance(obj, dict) and _is_state_dict(obj.get(weights_key)):
        kind, weights = "checkpoint", obj[weights_key]
        rest = {k: v for k, v in obj.items() if k != weights_key}
    else:
        raise SystemExit(
            f"{filename}: not a state dict and no tensor dict under {weights_key!r} "
            f"(top-level keys: {list(obj)[:10] if isinstance(obj, dict) else type(obj).__name__})"
        )
    dropped = [k for k in rest if k in drop]
    entries = {k: v for k, v in rest.items() if k not in drop}
    zinfo = _zip_info(src_path)

    tensors = _prepare_tensors(weights)
    try:
        encoded = sio.encode_entry(entries)
    except TypeError as e:
        raise SystemExit(f"{filename}: {e}. Pass --drop <entry> if it is training-only state.")
    meta = {
        "format": sio.SIDECAR_FORMAT,
        "format_version": sio.SIDECAR_FORMAT_VERSION,
        "kind": kind,
        "weights_key": weights_key if kind == "checkpoint" else None,
        "source": {"repo_id": repo_id, "filename": filename},
        "tensor_count": len(tensors),
        "parameter_count": sum(t.numel() for t in tensors.values()),
        "dropped_entries": dropped,
        "zip_info": zinfo,
        "entries": encoded,
    }

    try:
        save_file(tensors, st_path, metadata={"format": "pt", "source_repo": repo_id, "source_file": filename})
        sio.write_json(js_path, meta)

        # ---- verification: reload from disk, compare with what the pickle gave us ----
        back = load_file(st_path)
        if back.keys() != weights.keys():
            raise AssertionError(f"key mismatch: {set(back) ^ set(weights)}")
        for k, t in weights.items():
            b = back[k]
            if b.dtype != t.dtype or b.shape != t.shape or not torch.equal(
                b.contiguous().view(torch.uint8), t.detach().cpu().contiguous().view(torch.uint8)
            ):
                raise AssertionError(f"tensor {k} is not bit-identical after reload")
        with open(js_path, "r", encoding="utf-8") as f:
            meta_back = json.load(f)
        if not sio.entries_equal(sio.decode_entry(meta_back["entries"]), entries):
            raise AssertionError("JSON entries do not decode back to the original values")
        if meta_back["zip_info"] != zinfo:
            raise AssertionError("zip_info mismatch")
    except BaseException:
        for p in (st_path, js_path):
            if os.path.exists(p):
                os.remove(p)
        raise

    mb = os.path.getsize(st_path) / 2**20
    print(
        f"[{filename}] OK: {len(tensors)} tensors bit-identical, {mb:.1f} MiB -> {st_path}; "
        f"entries={sorted(entries)} dropped={dropped} zip_info={zinfo}"
    )
    del obj, weights, tensors, back
    return st_path, js_path


# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #

MIT_TEXT = """MIT License

Copyright (c) {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""

# source repo -> (credit line, copyright holder line of the original MIT licence)
ORIGINALS = {
    "suno/bark": (
        "Bark is by [Suno](https://github.com/suno-ai/bark) (original licence: "
        "[suno-ai/bark LICENSE](https://github.com/suno-ai/bark/blob/main/LICENSE)).",
        "Suno, Inc",
    ),
    "GitMylo/bark-voice-cloning": (
        "The quantizers are by [GitMylo](https://huggingface.co/GitMylo) "
        "([model repo](https://huggingface.co/GitMylo/bark-voice-cloning), "
        "[code](https://github.com/gitmylo/bark-voice-cloning-HuBERT-quantizer), MIT licensed; "
        "copyright line as in the code repository's LICENSE).",
        "2023 Mylo",
    ),
}

README_TEMPLATE = """---
license: mit
library_name: safetensors
tags:
- bark
- text-to-speech
- safetensors
base_model:
- {source_repo}
---

# {title}

Converted from pickle (.pt/.pth) to safetensors plus a JSON config; weights not retrained.

Lossless [safetensors](https://github.com/huggingface/safetensors) conversion of the checkpoints in
[`{source_repo}`](https://huggingface.co/{source_repo}) (MIT licence, same as the originals).
No pickle is needed to load them.

For each original file `<name>.<ext>` there are two files here:

- `<name>.safetensors`: the weights; keys, dtypes and values are identical to the original
  (verified bit-for-bit after reloading when the file was written).
- `<name>.json`: the non-tensor entries of the original pickle (`model_args`, `config`,
  `best_val_loss`, `iter_num`, and for the voice-cloning quantizers the `.info` block) as plain JSON.
  Training-only optimizer state of the Bark checkpoints is not included (see `dropped_entries`).

## Files

{files}

## Usage

```python
import json
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

path = hf_hub_download("{repo_hint}", "{example}.safetensors")
state_dict = load_file(path)
meta = json.load(open(hf_hub_download("{repo_hint}", "{example}.json")))
```

Used by [tts_webui_extension.bark](https://github.com/rsxdalv/tts_webui_extension.bark), which
prefers these files and falls back to the originals.

## Credits

Original weights: [`{source_repo}`](https://huggingface.co/{source_repo}). {credit}
Converted with `scripts/convert_to_safetensors.py` from the extension repository.

## Licence

{license_text}
"""


def build_readme(source_repo: str, target_repo: str, names: List[str]) -> str:
    credit, holder = ORIGINALS.get(source_repo, ("", None))
    license_text = (
        MIT_TEXT.format(holder=holder)
        if holder
        else f"MIT, as the original [`{source_repo}`](https://huggingface.co/{source_repo}); see it for the copyright line."
    )
    return README_TEMPLATE.format(
        title=target_repo.split("/")[-1],
        source_repo=source_repo,
        repo_hint=target_repo,
        files="\n".join(f"- `{n}.safetensors` + `{n}.json`" for n in sorted(names)),
        example=sorted(names)[0] if names else "model",
        credit=credit,
        license_text=license_text,
    )


def upload(out_dir: str, source_repo: str, target_repo: str, stems: List[str], api=None) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("--upload needs the HF_TOKEN environment variable (a write token). Nothing was uploaded.")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    names = set(stems)
    try:  # keep the README listing complete when several runs target the same repo
        names |= {os.path.splitext(f)[0] for f in api.list_repo_files(target_repo) if f.endswith(".safetensors")}
    except Exception:
        pass
    readme_path = os.path.join(out_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(build_readme(source_repo, target_repo, sorted(names)))

    api.create_repo(target_repo, repo_type="model", exist_ok=True)  # public by default
    for stem in stems:
        for ext in (".safetensors", ".json"):
            print(f"uploading {stem}{ext} -> {target_repo}")
            api.upload_file(
                path_or_fileobj=os.path.join(out_dir, stem + ext),
                path_in_repo=stem + ext,
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"Add {stem} (safetensors)",
            )
    api.upload_file(
        path_or_fileobj=readme_path, path_in_repo="README.md", repo_id=target_repo,
        repo_type="model", commit_message="Update README",
    )
    print(f"done: https://huggingface.co/{target_repo}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id", help="source repo on the Hub, e.g. suno/bark")
    ap.add_argument("files", nargs="+", help="file names inside the repo, e.g. text_2.pt")
    ap.add_argument("--out", default="safetensors_out", help="output directory (default: %(default)s)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--local-dir", default=None, help="download directory for the originals (default: <out>/_originals)")
    ap.add_argument("--weights-key", default="model")
    ap.add_argument("--drop", action="append", default=None, help="checkpoint entry not to convert (repeatable; default: optimizer)")
    ap.add_argument("--unsafe-pickle", action="store_true", help="fall back to torch.load(weights_only=False) for trusted files that weights_only=True rejects")
    ap.add_argument("--upload", metavar="HF_REPO_ID", help="create/update this public model repo with the converted files (HF_TOKEN from the environment)")
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    local_dir = args.local_dir or os.path.join(args.out, "_originals")
    drop = tuple(args.drop) if args.drop else ("optimizer",)
    stems = []
    for name in args.files:
        src = name if os.path.isfile(name) else hf_hub_download(args.repo_id, name, revision=args.revision, local_dir=local_dir)
        convert_file(src, args.out, args.repo_id, os.path.basename(name), args.weights_key, drop, args.unsafe_pickle)
        stems.append(os.path.splitext(os.path.basename(name))[0])
    if args.upload:
        upload(args.out, args.repo_id, args.upload, stems)
    else:
        print(f"Converted {len(stems)} file(s) into {args.out}. Re-run with --upload <hf_repo_id> (and HF_TOKEN set) to publish.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
