# Extension adapter for Bark

License - the source code within this repository is licensed under the MIT license.
This is a stub extension for Bark text-to-speech model.

## Safetensors weights

Bark's checkpoints and the voice-cloning quantizers are pickles (`.pt` / `.pth`). The extension now
prefers safetensors copies and falls back to the original files:

| What | Prefers | Falls back to |
| --- | --- | --- |
| Bark text / coarse / fine (big and small) | `rsxdalv/suno` (`big/` and `small/` folders, already published), then `rsxdalv/bark-safetensors` | `suno/bark` `*.pt` (unchanged `bark.generation._load_model`) |
| Voice-cloning quantizers | `rsxdalv/bark-voice-cloning-safetensors` | `GitMylo/bark-voice-cloning` `*.pth` (unchanged `_load_tokenizer`) |

The repo ids are constants at the top of `tts_webui_extension/bark/safetensors_io.py`. Files already on
disk are used without touching the network; a missing repo, no network or an unusable file silently
selects the original pickle. Set `BARK_SAFETENSORS=0` to always use the pickles. Where the loading
happens and how it is patched is described in `tts_webui_extension/bark/safetensors_patch.py`.

### Converting and uploading

```bash
pip install torch safetensors huggingface_hub numpy
python scripts/convert_to_safetensors.py suno/bark text.pt coarse.pt fine.pt text_2.pt coarse_2.pt fine_2.pt --out safetensors_out/bark
python scripts/convert_to_safetensors.py GitMylo/bark-voice-cloning quantifier_hubert_base_ls960.pth quantifier_hubert_base_ls960_14.pth quantifier_V1_hubert_base_ls960_23.pth --out safetensors_out/vc
```

Each `<name>.pt|pth` becomes `<name>.safetensors` plus `<name>.json` (model_args, config, best_val_loss, ...).
The script reloads the result and refuses to keep it unless every tensor is bit-identical. Add
`--upload <hf_repo_id>` (token from the `HF_TOKEN` environment variable) to publish them with a model card.
