# Mini Rohit Nano-SLM (`SmolLM2-135M-Instruct` Fine-Tune)

A domain-adapted **135M-parameter Small Language Model** fine-tuned from [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) using LoRA SFT with assistant-only loss masking and quantized to **98.87 MiB (`Q4_K_M` GGUF)** for low-latency, hallucination-resistant portfolio inference.

## Key Engineering Highlights

* **Compact Edge Footprint:** Shrunk from `256.63 MiB` (FP16) to **`98.87 MiB` (`Q4_K_M` GGUF)**—fitting well inside a strict `< 110 MB` budget for local Ollama or edge deployment without cloud GPU costs.
* **Unified `[CONTEXT]` Grounding Contract:** Trained 100% on structured `[CONTEXT]` + `[QUESTION]` ChatML pairs (including `NONE_FOUND` negative contexts), eliminating parametric hallucinations while preserving conversational fluency.
* **Assistant-Only Cross-Entropy Loss (`assistant_only_loss=True`):** Masks system and user prompt tokens during SFT so 100% of LoRA gradient updates optimize grounded assistant synthesis and prevent prompt leakage.
* **Leak-Free Group-Aware Splitting:** Strict `group_id` 85/15 split ensures unseen phrasings and held-out categories evaluate genuine generalization rather than memorization.

## Empirical Evaluation (`Base` vs. `Mini Rohit`)

Evaluated on 6 unseen recruiter and technical queries (`eval/benchmark.py` / `eval/benchmark_results.json`):

| Evaluation Dimension | Base `SmolLM2-135M` | Fine-Tuned `Mini Rohit` | Outcome |
| :--- | :---: | :---: | :--- |
| **Unseen Typo + Database Stack** (`datbases`) | PASS | **PASS** | Cleanly lists `MySQL, SQLite, ChromaDB, FAISS` |
| **Adjacent Cloud Tool Eagerness** (`Kubernetes`) | FAIL | **PASS** | States not listed yet + bridges to Docker/FastAPI + eagerness to learn |
| **Missing Metric Guardrail** (`CGPA`) | FAIL | **PASS** (Zero Hallucination) | Never fabricates fake grades/GPAs |
| **Project Architecture Grounding** (`ResourceScout`) | FAIL | **PASS** | Cites `_enforce_url_grounding_gate()` & Pydantic schemas verbatim |
| **Meta Architecture Self-Knowledge** | FAIL | **PASS** | Accurately describes `135M` LoRA + `< 110 MB` footprint |
| **`NONE_FOUND` Off-Topic Refusal** (`Amazon scraper`) | FAIL | **PASS** | Politely declines out-of-scope coding tasks |
| **Overall Pass Rate** | **1 / 6 (16.7%)** | **5 / 6 (83.3%)** | **+66.6% absolute gain** |

## Repository Structure

```text
mini-rohit-slm/
├── data/
│   ├── knowledge_base.json     # Verified profile, stack, and 7 engineering systems
│   ├── generate_dataset.py     # Unified-[CONTEXT] ChatML generator (group-aware split)
│   ├── train.jsonl             # Training split
│   └── val.jsonl               # Held-out validation split
├── notebooks/
│   └── train_mini_rohit.py     # LoRA SFT (r=16, alpha=32, assistant_only_loss) + export
├── eval/
│   ├── benchmark.py            # Side-by-side base vs. fine-tuned generalization suite
│   └── benchmark_results.json  # Logged evaluation outputs
├── Modelfile                   # Local Ollama deployment config
└── README.md
```

## Quickstart (Local Ollama Inference)

1. Download `mini-rohit-smollm2-135m-q4_k_m.gguf` (`98.87 MiB`) from Hugging Face Hub.
2. Build and run locally with Ollama:

```bash
ollama create mini-rohit -f Modelfile
ollama run mini-rohit
```

3. Query using the runtime `[CONTEXT]` contract (injected automatically by the portfolio's BM25 retriever):

```text
[CONTEXT]
Databases & Vector Stores: MySQL, SQLite, ChromaDB, FAISS.

[QUESTION]
what datbases do you work with ?
```

## Training Configuration

* **Base Model:** `HuggingFaceTB/SmolLM2-135M-Instruct`
* **LoRA Adapters:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
* **Optimization:** `8 epochs`, `batch_size=4`, `lr=2e-4` (cosine schedule, `8%` warmup), `fp16=True` on NVIDIA T4