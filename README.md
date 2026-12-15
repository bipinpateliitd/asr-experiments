# ASR experiments: Qwen3-ASR, Voxtral, Liquid LFM3-Omni and Qwen2.5-Omni

Notebooks for transcribing long audio (split into ~4 min chunks, mostly Hindi) and timing
inference on AWS SageMaker GPUs (g4dn T4, g5 A10G, g6 L4).

## Notebooks

| # | Notebook | What it does |
|---|----------|--------------|
| 01 | `01_download_model.ipynb` | Download Qwen3-ASR-1.7B |
| 02 | `02_inference_one_chunk.ipynb` | Transcribe one chunk (mp3/wav, auto vs Hindi) |
| 03 | `03_inference_timing.ipynb` | Time inference on chunks |
| 04–06 | `*_0.6B.ipynb` | Same as 01–03 for Qwen3-ASR-0.6B |
| 07 | `07_inference_vllm_g4dn*.ipynb` | Qwen3-ASR with vLLM on g4dn (T4) |
| 08 | `08_inference_vllm_g5.ipynb` | Qwen3-ASR with vLLM on g5 (A10G) |
| 09 | `09_inference_vllm_g6.ipynb` | Qwen3-ASR with vLLM on g6 (L4) |
| 10 | `10_batch_inference_t4.ipynb` | Batched Qwen3-ASR inference on T4 |
| 11 | `11_inference_vllm_voxtral_*.ipynb` | Mistral Voxtral-Mini-3B with vLLM |
| 12 | `12_inference_lfm3_omni.ipynb` | Liquid AI LFM3-Omni-2B with Transformers |
| 13 | `13_inference_vllm_qwen2.5_omni_3b.ipynb` | Qwen2.5-Omni-3B with vLLM (30 s segments) |
| – | `lg-3.ipynb` | LangGraph scratch notebook |

## Layout

```
src/asr/split_audio.py   # split long audio into chunks
models/                  # model config/tokenizer files only (weights are not in git)
outputs/                 # sample transcripts
data/                    # audio chunks (not in git): data/chunks/output_mp3, output_wav
```

## Setup

```bash
pip install -r requirements.txt          # Qwen3-ASR notebooks
```

Voxtral (11), LFM3-Omni (12) and Qwen2.5-Omni (13) need their own venv; the install cell is at the top of each notebook.
Put your audio chunks in `data/chunks/output_mp3/` and `data/chunks/output_wav/`, and download model
weights with the `snapshot_download` cell in each notebook.
