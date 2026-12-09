"""
Make Bark and the Bark voice-cloning quantizer prefer safetensors.

Where the pickle loading actually happens (none of it is in this repo):

* Bark models: ``bark.generation._load_model`` (package ``tts-webui.bark``), which
  ``torch.load``s ``text_2.pt`` etc. from ``~/.cache/suno/bark_v0``.
* Quantizer: ``tts_webui_extension.bark_voice_clone.main._load_tokenizer`` (repo
  ``rsxdalv/tts_webui_extension.bark_voice_clone``), which calls
  ``bark_hubert_quantizer.hubert_manager.HuBERTManager`` to download the ``.pth``
  into ``data/models/hubert`` and then ``torch.load``s it twice
  (``CustomTokenizer.load_from_checkpoint`` and an explicit ``load_state_dict``).

Neither dependency is forked: :func:`apply_safetensors_patches` wraps those two
functions at runtime. Each wrapper tries the safetensors copy first and calls
the original function, unchanged, when the copy is missing, unreachable or
unusable, so offline use and existing caches keep working.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import os
import sys
from typing import Any, Optional

from . import safetensors_io as sio

logger = logging.getLogger(__name__)

VOICE_CLONE_MODULE = "tts_webui_extension.bark_voice_clone.main"


# --------------------------------------------------------------------------- #
# Bark GPT models
# --------------------------------------------------------------------------- #


def _tied_groups(model) -> dict:
    groups: dict = {}
    for k, v in model.state_dict().items():
        groups.setdefault(v.data_ptr(), []).append(k)
    return groups


def build_bark_model(loaded: sio.LoadedSafetensors, model_type: str, device: str, GPTConfig, GPT, FineGPTConfig, FineGPT):
    """Rebuild what ``bark.generation._load_model`` builds, from a converted checkpoint.

    Mirrors the original step by step: ``vocab_size`` fix-up, ``_orig_mod.``
    prefix removal, extra/missing key validation (``.attn.bias`` ignored),
    ``load_state_dict(strict=False)``, ``eval()``, ``to(device)``. Missing keys
    are also accepted when they are tied to a key that was loaded (the fine
    model ties ``wtes[i+1]`` to ``lm_heads[i]``, and ``rsxdalv/suno`` stores
    only one of each pair).
    """
    if model_type in ("text", "coarse"):
        ConfigClass, ModelClass = GPTConfig, GPT
    elif model_type == "fine":
        ConfigClass, ModelClass = FineGPTConfig, FineGPT
    else:
        raise NotImplementedError(model_type)

    model_args = dict(loaded.entries["model_args"])
    if "input_vocab_size" not in model_args:
        model_args["input_vocab_size"] = model_args["vocab_size"]
        model_args["output_vocab_size"] = model_args["vocab_size"]
        del model_args["vocab_size"]
    model = ModelClass(ConfigClass(**model_args))

    state_dict = dict(loaded.state_dict)
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    model_keys = set(model.state_dict().keys())
    extra_keys = {k for k in set(state_dict) - model_keys if not k.endswith(".attn.bias")}
    missing_keys = {k for k in model_keys - set(state_dict) if not k.endswith(".attn.bias")}
    if missing_keys:
        groups = {k: g for g in _tied_groups(model).values() for k in g}
        missing_keys = {k for k in missing_keys if not any(o in state_dict for o in groups[k] if o != k)}
    if extra_keys:
        raise ValueError(f"extra keys found: {extra_keys}")
    if missing_keys:
        raise ValueError(f"missing keys: {missing_keys}")
    model.load_state_dict(state_dict, strict=False)
    n_params = model.get_num_params()
    val_loss = loaded.entries.get("best_val_loss")
    loss_txt = "n/a" if val_loss is None else round(float(val_loss), 3)
    logger.info(f"model loaded (safetensors, {loaded.origin}): {round(n_params / 1e6, 1)}M params, {loss_txt} loss")
    model.eval()
    model.to(device)
    return model


def _wrap_bark_load_model(gen_module: Any) -> None:
    original = gen_module._load_model

    def _load_model(ckpt_path, device, use_small=False, model_type="text"):
        loaded = None
        try:
            if model_type in ("text", "coarse", "fine") and sio.safetensors_enabled():
                small = bool(use_small or gen_module.USE_SMALL_MODELS)
                key = f"{model_type}_small" if small else model_type
                stem = os.path.splitext(gen_module.REMOTE_MODEL_PATHS[key]["file_name"])[0]
                loaded = sio.fetch_and_read(
                    sio.BARK_SAFETENSORS_SOURCES,
                    stem=stem,
                    local_dir=os.path.dirname(ckpt_path) or ".",
                    device="cpu",
                    suno_dir="small" if small else "big",
                    suno_type=model_type,
                )
            if loaded is not None:
                model = build_bark_model(
                    loaded, model_type, device,
                    gen_module.GPTConfig, gen_module.GPT, gen_module.FineGPTConfig, gen_module.FineGPT,
                )
                gen_module._clear_cuda_cache()
                if model_type == "text":
                    tokenizer = gen_module.BertTokenizer.from_pretrained("bert-base-multilingual-cased")
                    return {"model": model, "tokenizer": tokenizer}
                return model
        except Exception as e:
            logger.warning(
                "Bark %s: safetensors load failed (%s: %s); falling back to %s",
                model_type, type(e).__name__, e, ckpt_path,
            )
        return original(ckpt_path, device, use_small=use_small, model_type=model_type)

    _load_model._safetensors_first = True
    _load_model._original = original
    gen_module._load_model = _load_model


def patch_bark_generation() -> bool:
    try:
        gen = importlib.import_module("bark.generation")
    except ImportError:
        return False
    if getattr(gen._load_model, "_safetensors_first", False):
        return True
    _wrap_bark_load_model(gen)
    return True


# --------------------------------------------------------------------------- #
# Voice-cloning quantizer (bark_hubert_quantizer.CustomTokenizer)
# --------------------------------------------------------------------------- #


def build_quantizer(loaded: sio.LoadedSafetensors, device, CustomTokenizer):
    # Files without a ".info" member are the "old" format: CustomTokenizer's defaults.
    info = loaded.zip_info or {}
    model = CustomTokenizer(
        info.get("hidden_size", 1024),
        info.get("input_size", 768),
        info.get("output_size", 10000),
        info.get("version", 0),
    )
    model.load_state_dict(loaded.state_dict)
    if device:
        model = model.to(device)
    return model


def load_quantizer_safetensors(model: str, device) -> Optional[Any]:
    """Return a ``CustomTokenizer`` from the safetensors copy, or ``None`` to fall back."""
    if model not in sio.VOICE_CLONING_FILES or not sio.safetensors_enabled():
        return None
    try:
        from bark_hubert_quantizer.customtokenizer import CustomTokenizer

        loaded = sio.fetch_and_read(
            sio.VOICE_CLONING_SAFETENSORS_SOURCES,
            stem=os.path.splitext(model)[0],
            local_dir=sio.VOICE_CLONING_LOCAL_DIR,
            device="cpu",
        )
        if loaded is None:
            return None
        tokenizer = build_quantizer(loaded, device, CustomTokenizer)
        logger.info(f"quantizer loaded (safetensors, {loaded.origin})")
        return tokenizer
    except Exception as e:
        logger.warning("Quantizer %s: safetensors load failed (%s: %s); falling back to pickle", model, type(e).__name__, e)
        return None


def _patch_voice_clone_module(mod: Any) -> None:
    original = getattr(mod, "_load_tokenizer", None)
    if original is None or getattr(original, "_safetensors_first", False):
        return
    sig = inspect.signature(original)

    def _load_tokenizer(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        if a.get("repo") == sio.VOICE_CLONING_ORIGINAL_REPO and sio.safetensors_enabled():
            if getattr(mod, "tokenizer", None) is not None and not a.get("force_reload"):
                return mod.tokenizer  # same caching rule as the original
            tokenizer = load_quantizer_safetensors(a.get("model"), a.get("device", "cpu"))
            if tokenizer is not None:
                mod.tokenizer = tokenizer
                return tokenizer
        return original(*args, **kwargs)

    _load_tokenizer._safetensors_first = True
    _load_tokenizer._original = original
    mod._load_tokenizer = _load_tokenizer


class _PostImportPatcher:
    """Meta-path finder that patches the voice-clone module right after it is first imported."""

    def find_spec(self, name, path=None, target=None):
        if name != VOICE_CLONE_MODULE:
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            return None
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        original_exec = spec.loader.exec_module

        def exec_module(module):
            original_exec(module)
            try:
                _patch_voice_clone_module(module)
            except Exception as e:
                logger.warning("Could not patch voice cloning loader: %s", e)

        spec.loader.exec_module = exec_module
        return spec


def patch_voice_cloning() -> None:
    mod = sys.modules.get(VOICE_CLONE_MODULE)
    if mod is not None:
        _patch_voice_clone_module(mod)
    elif not any(isinstance(f, _PostImportPatcher) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportPatcher())


# --------------------------------------------------------------------------- #


def apply_safetensors_patches() -> None:
    """Idempotent and never raises: a failure here must not stop the extension."""
    if not sio.safetensors_enabled():
        logger.info("%s disabled: using original pickle checkpoints", sio.ENV_DISABLE)
        return
    try:
        patch_bark_generation()
    except Exception as e:
        logger.warning("Could not enable safetensors loading for Bark: %s", e)
    try:
        patch_voice_cloning()
    except Exception as e:
        logger.warning("Could not enable safetensors loading for voice cloning: %s", e)
