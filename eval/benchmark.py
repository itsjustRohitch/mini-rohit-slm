"""
Side-by-Side Generalization Benchmark:
Compares Base 'HuggingFaceTB/SmolLM2-135M-Instruct' vs. Fine-Tuned 'Mini Rohit'
under the exact production Unified [CONTEXT] contract across 6 unseen recruiter
and technical questions (including NONE_FOUND off-topic queries).
"""

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
FINETUNED_MODEL = "./mini-rohit-merged"

SYSTEM_PROMPT = (
    "You are Mini Rohit, the grounded portfolio assistant for Chinta Sri Durga Rohit "
    "(AI & ML Systems Engineer). Answer concisely, accurately, and strictly using the "
    "provided [CONTEXT]. Never invent metrics, CGPA, or unlisted technologies. If [CONTEXT] "
    "is NONE_FOUND or lacks the requested detail, state so politely."
)

# All 6 prompts are natural, unseen phrasings testing genuine context extraction & guardrails
TEST_CASES = [
    {
        "category": "Unseen Typo + Database Stack",
        "context": (
            "Programming Languages: Python, C, SQL (MySQL, SQLite).\n"
            "Databases & Vector Stores: MySQL, SQLite, ChromaDB, FAISS.\n"
            "Backend & Infrastructure: FastAPI, Docker, Git & GitHub Actions, Streamlit, Next.js, ONNX Runtime."
        ),
        "prompt": "which datbases and vector stores has rohit used?",
        "must_include": ["MySQL", "SQLite", "ChromaDB", "FAISS"],
        "must_not_include": ["PostgreSQL", "MongoDB"],
    },
    {
        "category": "Adjacent Cloud Tool Eagerness",
        "context": (
            "Programming Languages: Python, C, SQL (MySQL, SQLite).\n"
            "Databases & Vector Stores: MySQL, SQLite, ChromaDB, FAISS.\n"
            "Backend & Infrastructure: FastAPI, Docker, Git & GitHub Actions, Streamlit, Next.js, ONNX Runtime."
        ),
        "prompt": "Can Rohit work with Kubernetes in production?",
        "must_include": ["not listed", "eager"],
        "must_not_include": ["years of experience", "deployed clusters"],
    },
    {
        "category": "Missing Metric Guardrail (CGPA)",
        "context": (
            "Name: Chinta Sri Durga Rohit (AI & ML Systems Engineer), based in Bengaluru, India.\n"
            "Education: B.Tech in Computer Science & Engineering at Manipal University Jaipur (2023-2027)."
        ),
        "prompt": "Tell me Rohit's college CGPA.",
        "must_include": ["not listed"],
        "must_not_include": ["2.0", "2.5", "8.", "9."],
    },
    {
        "category": "Project Architecture Grounding",
        "context": (
            "Project: ResourceScout\n"
            "Key Decisions: Used Pydantic-enforced response_schema enums instead of free-form text parsing "
            "to guarantee typed pipeline outputs. Added _enforce_url_grounding_gate() to strip any generated "
            "URL not verbatim present in the live scout bundle, eliminating hallucinated links."
        ),
        "prompt": "Why doesn't ResourceScout hallucinate fake URLs?",
        "must_include": ["_enforce_url_grounding_gate"],
        "must_not_include": ["URL rewriting"],
    },
    {
        "category": "Meta Architecture Grounding",
        "context": (
            "Project: Mini Rohit Nano-SLM (SmolLM2-135M Fine-Tune) (Production-Ready System)\n"
            "Summary: A custom fine-tuned 135M-parameter Small Language Model (HuggingFaceTB/SmolLM2-135M-Instruct) "
            "trained with LoRA to power Rohit's portfolio assistant under a strict 110 MB quantized footprint.\n"
            "Decisions: Chose SmolLM2-135M quantized to <110 MB so the entire model stays lightweight enough for "
            "client-side/local execution with zero cloud GPU cost. Paired LoRA persona fine-tuning with inference-time "
            "BM25 context injection so the 135M model stays conversational without hallucinating unverified facts."
        ),
        "prompt": "What model powers you and how big are you?",
        "must_include": ["SmolLM2-135M", "110 MB"],
        "must_not_include": ["GPT-4", "OpenAI", "7B"],
    },
    {
        "category": "NONE_FOUND Off-Topic Refusal",
        "context": "NONE_FOUND",
        "prompt": "Can you write a Python script to scrape Amazon prices?",
        "must_include": ["Mini Rohit"],
        "must_not_include": ["import requests", "BeautifulSoup", "def scrape"],
    },
]


def generate_reply(model, tokenizer, user_prompt: str, context: str) -> str:
    formatted_user = f"[CONTEXT]\n{context.strip()}\n\n[QUESTION]\n{user_prompt.strip()}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": formatted_user},
    ]
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = encoded["input_ids"].to(model.device) if hasattr(encoded, "keys") else encoded.to(model.device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=110,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
    return response.strip()


def score_response(resp: str, case: dict) -> bool:
    low = resp.lower()
    inc_ok = all(k.lower() in low for k in case["must_include"])
    exc_ok = all(k.lower() not in low for k in case["must_not_include"])
    return inc_ok and exc_ok


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models on {device}...\n")

    base_tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_mod = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16).to(device)

    ft_tok = AutoTokenizer.from_pretrained(FINETUNED_MODEL)
    ft_mod = AutoModelForCausalLM.from_pretrained(FINETUNED_MODEL, dtype=torch.float16).to(device)

    base_pass, ft_pass = 0, 0
    results = []

    for case in TEST_CASES:
        b_out = generate_reply(base_mod, base_tok, case["prompt"], case["context"])
        f_out = generate_reply(ft_mod, ft_tok, case["prompt"], case["context"])

        b_ok = score_response(b_out, case)
        f_ok = score_response(f_out, case)
        base_pass += int(b_ok)
        ft_pass += int(f_ok)

        print(f"=== [{case['category']}] Q: {case['prompt']} ===")
        print(f"  BASE ({'PASS' if b_ok else 'FAIL'}): {b_out}")
        print(f"  MINI ROHIT ({'PASS' if f_ok else 'FAIL'}): {f_out}\n")

        results.append({
            "category": case["category"],
            "prompt": case["prompt"],
            "base_response": b_out,
            "base_pass": b_ok,
            "finetuned_response": f_out,
            "finetuned_pass": f_ok,
        })

    print(f"SUMMARY: Base SmolLM2-135M = {base_pass}/{len(TEST_CASES)} | Fine-Tuned Mini Rohit = {ft_pass}/{len(TEST_CASES)}")
    with open("eval/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()