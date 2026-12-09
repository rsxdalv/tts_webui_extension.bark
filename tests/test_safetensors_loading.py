"""Synthetic-checkpoint tests: no network, no real weights."""

import importlib.util
import json
import os
import sys
import types
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from tts_webui_extension.bark import safetensors_io as sio  # noqa: E402
from tts_webui_extension.bark import safetensors_patch as sp  # noqa: E402

_spec = importlib.util.spec_from_file_location("convert_to_safetensors", os.path.join(REPO_ROOT, "scripts", "convert_to_safetensors.py"))
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    sio._failed.clear()
    monkeypatch.delenv(sio.ENV_DISABLE, raising=False)
    import huggingface_hub

    def _no_network(**kw):  # HF_HUB_OFFLINE is read at import time, so stub the download itself
        raise OSError("network disabled in tests")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _no_network)
    yield
    sio._failed.clear()


# ----------------------------------------------------------------- JSON codec
def test_json_codec_is_lossless():
    entries = {
        "best_val_loss": np.float64(1.2919732055664062),
        "iter_num": 100000,
        "flag": False,
        "tup": (1, 2.5, "x"),
        "t": torch.tensor(0.1, dtype=torch.float32),
        "nested": {"a": [1, (2, 3)], "none": None},
    }
    back = sio.decode_entry(json.loads(json.dumps(sio.encode_entry(entries))))
    assert sio.entries_equal(entries, back)
    assert isinstance(back["best_val_loss"], np.float64) and isinstance(back["tup"], tuple)
    assert not sio.entries_equal({"a": np.float64(1.0)}, {"a": 1.0})  # types matter


def test_json_codec_rejects_what_it_cannot_store():
    with pytest.raises(TypeError):
        sio.encode_entry({"w": torch.zeros(3)})
    with pytest.raises(TypeError):
        sio.encode_entry({"o": object()})
    with pytest.raises(TypeError):
        sio.encode_entry({1: "int key"})


# ------------------------------------------------------------------ converter
def _write_checkpoint(path, tied=True):
    w = torch.randn(4, 3)
    model = {"_orig_mod.a.weight": torch.randn(2, 2), "_orig_mod.b.weight": w}
    if tied:
        model["_orig_mod.c.weight"] = w  # shared storage, like Bark's fine model
    torch.save(
        {
            "model": model,
            "optimizer": {"state": {0: {"step": torch.tensor([1.0])}}},
            "model_args": {"n_layer": 1, "vocab_size": 8},
            "iter_num": 5,
            "best_val_loss": np.float64(2.5),
            "config": {"lr": 1e-4, "compile": True},
        },
        path,
    )


def test_convert_checkpoint_roundtrip(tmp_path):
    src = tmp_path / "fake_2.pt"
    _write_checkpoint(src)
    st, js = conv.convert_file(str(src), str(tmp_path / "out"), "x/y", "fake_2.pt", unsafe=True)
    from safetensors.torch import load_file

    sd = load_file(st)
    orig = torch.load(src, weights_only=False)["model"]
    assert sd.keys() == orig.keys()  # tied keys are all kept
    assert all(torch.equal(sd[k], orig[k]) for k in sd)
    meta = json.load(open(js))
    assert meta["dropped_entries"] == ["optimizer"] and meta["kind"] == "checkpoint"
    assert meta["entries"]["model_args"] == {"n_layer": 1, "vocab_size": 8}
    assert meta["entries"]["best_val_loss"] == {"__numpy__": "float64", "value": 2.5}
    loaded = sio.read_sidecar(st, js)
    assert isinstance(loaded.entries["best_val_loss"], np.float64)


def test_convert_state_dict_zip_with_info(tmp_path):
    src = tmp_path / "q.pth"
    torch.save({"lstm.w": torch.randn(3, 3), "fc.bias": torch.randn(5)}, src)
    with zipfile.ZipFile(src, "a") as z:  # what CustomTokenizer.save() does
        z.writestr("q/.info", json.dumps({"input_size": 3, "hidden_size": 4, "output_size": 5, "version": 1}))
    st, js = conv.convert_file(str(src), str(tmp_path / "out"), "x/y", "q.pth")
    loaded = sio.read_sidecar(st, js)
    assert loaded.zip_info == {"input_size": 3, "hidden_size": 4, "output_size": 5, "version": 1}
    assert loaded.entries == {}


def test_convert_removes_outputs_on_failure(tmp_path, monkeypatch):
    src = tmp_path / "fake.pt"
    _write_checkpoint(src)
    monkeypatch.setattr(sio, "entries_equal", lambda a, b: False)
    with pytest.raises(AssertionError):
        conv.convert_file(str(src), str(tmp_path / "out"), "x/y", "fake.pt", unsafe=True)
    assert os.listdir(tmp_path / "out") == []


def test_upload_requires_token_and_uploads_only_converted(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        conv.upload(str(tmp_path), "suno/bark", "me/x", ["a"])

    monkeypatch.setenv("HF_TOKEN", "dummy")
    for ext in (".safetensors", ".json"):
        (tmp_path / f"a{ext}").write_bytes(b"x")

    class FakeApi:
        def __init__(self):
            self.uploaded = []

        def list_repo_files(self, repo):
            return ["old.safetensors", "old.json"]

        def create_repo(self, repo, **kw):
            self.repo = repo

        def upload_file(self, path_or_fileobj, path_in_repo, **kw):
            self.uploaded.append(path_in_repo)

    api = FakeApi()
    conv.upload(str(tmp_path), "suno/bark", "me/x", ["a"], api=api)
    assert api.uploaded == ["a.safetensors", "a.json", "README.md"]
    readme = (tmp_path / "README.md").read_text()
    assert "license: mit" in readme and "suno/bark" in readme and "`old.safetensors`" in readme


# ------------------------------------------------------------- Bark fallback
bark_model = pytest.importorskip("bark.model")
bark_model_fine = pytest.importorskip("bark.model_fine")


class _Tok:
    @staticmethod
    def from_pretrained(name):
        return f"tokenizer:{name}"


def _fake_gen(tmp_path, ckpt_dir):
    calls = []

    def original(ckpt_path, device, use_small=False, model_type="text"):
        calls.append((ckpt_path, model_type))
        return "ORIGINAL"

    ns = types.SimpleNamespace(
        _load_model=original,
        USE_SMALL_MODELS=False,
        REMOTE_MODEL_PATHS={
            "coarse": {"file_name": "coarse_2.pt"}, "coarse_small": {"file_name": "coarse.pt"},
            "text": {"file_name": "text_2.pt"}, "text_small": {"file_name": "text.pt"},
            "fine": {"file_name": "fine_2.pt"}, "fine_small": {"file_name": "fine.pt"},
        },
        GPTConfig=bark_model.GPTConfig, GPT=bark_model.GPT,
        FineGPTConfig=bark_model_fine.FineGPTConfig, FineGPT=bark_model_fine.FineGPT,
        BertTokenizer=_Tok, _clear_cuda_cache=lambda: None,
    )
    sp._wrap_bark_load_model(ns)
    return ns, calls


def _tiny_gpt_checkpoint(dirpath, stem="coarse_2", vocab_key="vocab_size"):
    args = {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 16, "bias": False, vocab_key: 32, "dropout": 0.0}
    if vocab_key == "input_vocab_size":
        args["output_vocab_size"] = 32
    cfg = dict(args)
    if "vocab_size" in cfg:
        cfg["input_vocab_size"] = cfg["output_vocab_size"] = cfg.pop("vocab_size")
    torch.manual_seed(0)
    m = bark_model.GPT(bark_model.GPTConfig(**cfg))
    sd = {"_orig_mod." + k: v.clone() for k, v in m.state_dict().items() if not k.endswith(".attn.bias")}
    torch.save({"model": sd, "model_args": args, "best_val_loss": np.float64(1.5)}, os.path.join(dirpath, stem + ".pt"))
    return m


def _convert(dirpath, stem):
    conv.convert_file(os.path.join(dirpath, stem + ".pt"), str(dirpath), "suno/bark", stem + ".pt", unsafe=True)


def test_prefers_local_safetensors_and_matches_pickle(tmp_path):
    ref = _tiny_gpt_checkpoint(str(tmp_path))
    _convert(str(tmp_path), "coarse_2")
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    model = ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", use_small=False, model_type="coarse")
    assert model != "ORIGINAL" and calls == []
    assert not model.training
    x = torch.randint(0, 32, (1, 10))
    with torch.no_grad():
        assert torch.equal(model(x)[0], ref.eval()(x)[0])


def test_falls_back_when_no_safetensors_available(tmp_path):
    _tiny_gpt_checkpoint(str(tmp_path))  # only the pickle, offline
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    assert ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", model_type="coarse") == "ORIGINAL"
    assert calls == [(str(tmp_path / "coarse_2.pt"), "coarse")]


def test_falls_back_on_corrupt_json_or_weights(tmp_path):
    _tiny_gpt_checkpoint(str(tmp_path))
    _convert(str(tmp_path), "coarse_2")
    (tmp_path / "coarse_2.json").write_text("{not json")
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    assert ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", model_type="coarse") == "ORIGINAL"
    (tmp_path / "coarse_2.json").unlink()
    _convert(str(tmp_path), "coarse_2")
    (tmp_path / "coarse_2.safetensors").write_bytes(b"garbage")
    assert ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", model_type="coarse") == "ORIGINAL"
    assert len(calls) == 2


def test_falls_back_on_mismatched_keys(tmp_path):
    _tiny_gpt_checkpoint(str(tmp_path))
    _convert(str(tmp_path), "coarse_2")
    from safetensors.torch import load_file, save_file

    sd = load_file(str(tmp_path / "coarse_2.safetensors"))
    sd.pop(next(iter(sd)))
    save_file(sd, str(tmp_path / "coarse_2.safetensors"))
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    assert ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", model_type="coarse") == "ORIGINAL"


def test_env_switch_disables(tmp_path, monkeypatch):
    _tiny_gpt_checkpoint(str(tmp_path))
    _convert(str(tmp_path), "coarse_2")
    monkeypatch.setenv(sio.ENV_DISABLE, "0")
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    assert ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", model_type="coarse") == "ORIGINAL"


def test_hub_failure_is_remembered_and_falls_back(tmp_path, monkeypatch):
    _tiny_gpt_checkpoint(str(tmp_path))
    attempts = []

    def boom(**kw):
        attempts.append(kw["filename"])
        raise OSError("no network")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: boom(**kw))
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    for _ in range(2):
        assert ns._load_model(str(tmp_path / "coarse_2.pt"), "cpu", model_type="coarse") == "ORIGINAL"
    # each source/file tried once, not once per load
    assert len(attempts) == len(set(attempts)) and len(calls) == 2


def test_suno_layout_with_tied_fine_embeddings_and_text_tokenizer(tmp_path):
    """rsxdalv/suno layout: big/<type>.safetensors + big/<type>_model_config.json; tied keys stored once."""
    from safetensors.torch import save_file

    cfg = bark_model_fine.FineGPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=16, bias=False, input_vocab_size=32,
                                        output_vocab_size=32, dropout=0.0, n_codes_total=4, n_codes_given=1)
    torch.manual_seed(0)
    fine = bark_model_fine.FineGPT(cfg).eval()
    sd = {k: v.clone() for k, v in fine.state_dict().items() if not k.endswith(".attn.bias")}
    for i in range(1, 3):
        sd.pop(f"transformer.wtes.{i}.weight")  # as in the published files
    d = tmp_path / "big"
    d.mkdir()
    save_file(sd, str(d / "fine.safetensors"))
    (d / "fine_model_config.json").write_text(json.dumps({
        "model_config": {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 16, "bias": False, "dropout": 0.0,
                         "n_codes_total": 4, "n_codes_given": 1, "input_vocab_size": 32, "output_vocab_size": 32},
        "model_type": "fine", "torch_dtype": "float32", "best_val_loss": 2.0}))
    ns, calls = _fake_gen(tmp_path, str(tmp_path))
    (tmp_path / "fine_2.pt").write_bytes(b"")  # path only needs a directory
    model = ns._load_model(str(tmp_path / "fine_2.pt"), "cpu", use_small=False, model_type="fine")
    assert model != "ORIGINAL"
    x = torch.randint(0, 32, (1, 8, 4))
    with torch.no_grad():
        assert torch.equal(model(2, x), fine(2, x))

    # the bf16 variant is a different (lossy) conversion and must be refused
    cfgp = d / "fine_model_config.json"
    c = json.loads(cfgp.read_text()); c["torch_dtype"] = "bfloat16"; cfgp.write_text(json.dumps(c))
    assert ns._load_model(str(tmp_path / "fine_2.pt"), "cpu", use_small=False, model_type="fine") == "ORIGINAL"


def test_text_model_returns_model_and_tokenizer(tmp_path):
    from safetensors.torch import save_file

    args = {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 16, "bias": False,
            "input_vocab_size": 40, "output_vocab_size": 32, "dropout": 0.0}
    m = bark_model.GPT(bark_model.GPTConfig(**args))
    save_file({k: v.clone() for k, v in m.state_dict().items() if not k.endswith(".attn.bias")}, str(tmp_path / "text_2.safetensors"))
    sio.write_json(str(tmp_path / "text_2.json"), {
        "format": sio.SIDECAR_FORMAT, "format_version": 1, "kind": "checkpoint", "zip_info": None,
        "entries": sio.encode_entry({"model_args": args, "best_val_loss": np.float64(1.0)})})
    ns, _ = _fake_gen(tmp_path, str(tmp_path))
    out = ns._load_model(str(tmp_path / "text_2.pt"), "cpu", model_type="text")
    assert out["tokenizer"] == "tokenizer:bert-base-multilingual-cased" and out["model"] is not None


def test_patch_is_idempotent_on_real_module():
    gen = pytest.importorskip("bark.generation")
    assert sp.patch_bark_generation() and sp.patch_bark_generation()
    assert gen._load_model._safetensors_first and not getattr(gen._load_model._original, "_safetensors_first", False)


# ------------------------------------------------------------ voice cloning
customtokenizer = pytest.importorskip("bark_hubert_quantizer.customtokenizer")


def _fake_vc_module(calls):
    mod = types.ModuleType("fake_vc")
    mod.tokenizer = None

    def _load_tokenizer(model="quantifier_hubert_base_ls960_14.pth", repo="GitMylo/bark-voice-cloning", force_reload=False, device="cpu"):
        calls.append((model, repo))
        return "ORIGINAL"

    mod._load_tokenizer = _load_tokenizer
    return mod


def test_quantizer_prefers_safetensors_then_falls_back(tmp_path, monkeypatch):
    CT = customtokenizer.CustomTokenizer
    torch.manual_seed(0)
    ref = CT(8, 6, 10, 1)
    src = tmp_path / "quantifier_V1_hubert_base_ls960_23.pth"
    torch.save(ref.state_dict(), src)
    with zipfile.ZipFile(src, "a") as z:
        z.writestr(f"{src.stem}/.info", json.dumps({"input_size": 6, "hidden_size": 8, "output_size": 10, "version": 1}))
    local = tmp_path / "hubert"
    conv.convert_file(str(src), str(local), sio.VOICE_CLONING_ORIGINAL_REPO, src.name)
    monkeypatch.setattr(sio, "VOICE_CLONING_LOCAL_DIR", str(local))

    calls = []
    mod = _fake_vc_module(calls)
    sp._patch_voice_clone_module(mod)
    tok = mod._load_tokenizer(model=src.name)
    assert tok != "ORIGINAL" and calls == [] and mod.tokenizer is tok
    x = torch.randn(7, 6)
    assert torch.equal(tok.get_token(x), ref.get_token(x))
    assert mod._load_tokenizer(model=src.name) is tok  # cached like the original

    # other repos (community quantizers) and unknown files go straight to the original
    assert mod._load_tokenizer(model="es_tokenizer.pth", repo="Lancer1408/bark-es-tokenizer", force_reload=True) == "ORIGINAL"
    # known file, nothing available -> original
    mod.tokenizer = None
    assert mod._load_tokenizer(model="quantifier_hubert_base_ls960.pth") == "ORIGINAL"
    assert [c[1] for c in calls] == ["Lancer1408/bark-es-tokenizer", "GitMylo/bark-voice-cloning"]


def test_quantizer_old_format_uses_default_architecture(tmp_path):
    CT = customtokenizer.CustomTokenizer
    loaded = sio.LoadedSafetensors(state_dict=CT().state_dict(), entries={}, zip_info=None, origin="t")
    tok = sp.build_quantizer(loaded, "cpu", CT)
    assert (tok.input_size, tok.hidden_size, tok.output_size, tok.version) == (768, 1024, 10000, 0)


def test_post_import_hook_patches_voice_clone_module(tmp_path, monkeypatch):
    pkg = tmp_path / "tts_webui_extension" / "bark_voice_clone"
    pkg.mkdir(parents=True)
    (pkg / "main.py").write_text(
        "tokenizer = None\n"
        "def _load_tokenizer(model='quantifier_hubert_base_ls960_14.pth', repo='GitMylo/bark-voice-cloning', force_reload=False, device='cpu'):\n"
        "    return 'ORIGINAL'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, sp.VOICE_CLONE_MODULE, raising=False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    importlib.invalidate_caches()
    sp.patch_voice_cloning()
    mod = importlib.import_module(sp.VOICE_CLONE_MODULE)
    assert mod._load_tokenizer._safetensors_first
    assert mod._load_tokenizer(model="quantifier_hubert_base_ls960.pth") == "ORIGINAL"  # nothing local, offline -> original
    assert not any(isinstance(f, sp._PostImportPatcher) for f in sys.meta_path)  # one-shot
    monkeypatch.delitem(sys.modules, sp.VOICE_CLONE_MODULE, raising=False)
