# QnAce SER - checkpoint investigation and restore

Source package (user's machine): `C:\Users\Srikanth\Desktop\ESR\` = config.json, pytorch_model.bin (381,004,151 bytes), qnace_emotion_model.py, README.md, requirements.txt, gitattributes. The files were READ (staged copy) - nothing was retrained, fine-tuned or modified.

## What was verified (cloud sandbox, CPU, real checkpoint)
| Check | Result |
|---|---|
| Pickle safety | zip checkpoint; globals only `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch.FloatStorage`; loads with `torch.load(weights_only=True)` (the package's own loader uses `weights_only=False`, which AECI does NOT use) |
| Structure | dict with 3 keys: `model_state_dict` (229 float32 tensors, 95,227,911 parameters), `emotions`, `config` (training config incl. dropout 0.3, target_sr 16000, max_audio_len 8.0). It is NOT a raw state dict. |
| Compatibility | strict `load_state_dict` into the supplied `EmotionModel` (wav2vec2-base + attention pooling + 4-layer classifier) succeeded - no missing / unexpected keys. The new-style weight-norm keys (`parametrizations.weight.original0/1`) match this torch / transformers; AECI's key-remap covers old-style `weight_g/weight_v` too. |
| Labels | config.json `id2label` == checkpoint `emotions` == `[anger, fear, happy, neutral, sad, surprise]`; `label2id` consistent; classifier output dim = 6 = `num_labels` |
| Inference | real forward passes on tests/audio recordings: probabilities sum to 1, labels reach the output, deterministic, silence -> not_applicable |
| Integration | `IncidentSession` with the real agent attaches SER to the turn and to `final["ser_evidence"]` / `ser_by_turn`; emergency type, severity and service are identical with and without SER (evidence only, as designed) |

## Incompatibilities / findings
* The package's `load_qnace_emotion_model()` expects a `.pth` named `QnAce_Voice-Model.pth`; the delivered file is `pytorch_model.bin` with the same dict layout. AECI's agent already looks for `pytorch_model.bin` - no conversion needed.
* `qnace_emotion_model.py` imports `librosa` at module top: librosa must be installed in the conda env (it is in the package's requirements.txt). In the sandbox the first attempt failed with "No module named librosa" until it was installed.
* `EmotionModel.__init__` downloads `facebook/wav2vec2-base` only to overwrite it; AECI builds the same architecture from `Wav2Vec2Config()` (strict load proves the shapes match) so no download is needed. Non-shape hyper-parameters of that config are not stored in the checkpoint; in eval mode they do not matter for inference.
* Model behaviour (not a bug, but say it): on the project's fixture clips the model returned fear 0.61 (plain speech), fear 0.82 (shouted proxy) and sad 0.85 (speech + rain noise). It was trained on acted corpora, is uncalibrated, and its 77.29% is on its own split. SER stays evidence only and is never a distress probability.

## Code changes
* `ser_qnace_agent.py`: `device` is now `auto` (default) / `cpu` / `cuda`, from the argument or `QNACE_DEVICE`; resolved at load time and reported in `load_info` (`device`, `device_requested`, `gpu`, `device_note`); on CUDA out-of-memory the model moves to the CPU instead of failing the call (a 6 GB GPU is shared with ASR and the LLM). Previously it was hard-wired to CPU.
* `tools/verify_qnace_ser.py` (new): run on the RTX 3050 laptop; prints structure, label check, device actually used, GPU name, peak VRAM, scores and `SER OPERATIONAL: yes/no` (yes only if real inference returned ok).
* `run_aeci_with_ser.bat` (new): sets `QNACE_MODEL_DIR=C:\Users\Srikanth\Desktop\ESR` and `QNACE_DEVICE=auto`, starts the GUI.
* `tests/test_ser_real_checkpoint.py` (new, 11 tests): 3 device tests always run; 8 real-checkpoint tests skip when the package is absent.

## NOT done / NOT verified
* **No inference on the RTX 3050.** The Linux helper on the laptop could not start (it needs ~17 GB free disk), and the cloud sandbox has no GPU, so GPU loading, VRAM use and the CUDA path are untested. Until `tools/verify_qnace_ser.py` prints `SER OPERATIONAL: yes (device=cuda)` on your machine, SER is operational on CPU only, in the sandbox.
* `QNACE_MODEL_DIR` could not be set permanently from here (no shell on the laptop): use the .bat or `setx QNACE_MODEL_DIR "C:\Users\Srikanth\Desktop\ESR"`.
* The real GUI with SER was not run. SER accuracy on emergency calls is unknown.
