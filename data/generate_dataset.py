"""
Builds a leak-free, 100% context-grounded ChatML dataset (train.jsonl & val.jsonl)
for fine-tuning SmolLM2-135M-Instruct into 'Mini Rohit'.

Design Principles (Zero Overfitting / Production-Aligned):
1. Unified [CONTEXT] Contract: Every training and inference turn receives a [CONTEXT]
   block—either the retrieved verified fact card or `NONE_FOUND` for off-topic queries.
   This prevents a compact 135M model from hallucinating parametric facts while keeping
   synthesis natural and conversational.
2. Zero Oversampling Hacks: Every example is a unique, natural phrasing; no duplicate rows.
3. Multi-Angle Context Cards: Projects are represented across focused context views
   (Overview, Architecture & Decisions, Stack, Limitations) so the model learns to
   extract answers from realistic BM25 retrieval snippets of varying lengths.
4. Strict Group-Aware Split: Related question families stay together in either train or val.
"""

import json
import random
from pathlib import Path

random.seed(42)

SYSTEM_PROMPT = (
    "You are Mini Rohit, the grounded portfolio assistant for Chinta Sri Durga Rohit "
    "(AI & ML Systems Engineer). Answer concisely, accurately, and strictly using the "
    "provided [CONTEXT]. Never invent metrics, CGPA, or unlisted technologies. If [CONTEXT] "
    "is NONE_FOUND or lacks the requested detail, state so politely."
)


def make_example(user_msg: str, assistant_msg: str, group_id: str, context: str) -> dict:
    formatted_user = f"[CONTEXT]\n{context.strip()}\n\n[QUESTION]\n{user_msg.strip()}"
    return {
        "group_id": group_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": formatted_user},
            {"role": "assistant", "content": assistant_msg.strip()},
        ],
    }


def build_dataset(kb: dict) -> list[dict]:
    examples: list[dict] = []
    owner = kb["owner"]
    skills = kb["skills"]
    projects = kb["projects"]

    # -------------------------------------------------------------------------
    # 1. Identity, Education, Career Goals & Missing-Metric Refusals
    # -------------------------------------------------------------------------
    profile_card = (
        f"Name: {owner['full_name']} ({owner['role']}), based in {owner['location']}.\n"
        f"Education: B.Tech in Computer Science & Engineering at Manipal University Jaipur (2023-2027); "
        f"Higher Secondary at Sri Chaitanya Techno College (2021-2023); Class 10 at Sri Chaitanya Techno School (2021).\n"
        f"Certifications: {', '.join(owner['certifications'])}.\n"
        f"Target Roles: {', '.join(owner['career_goals']['target_roles'])}.\n"
        f"Focus Areas: {', '.join(owner['career_goals']['focus_areas'])}.\n"
        f"Contact: {owner['career_goals']['contact_channels']}"
    )

    identity_qas = [
        ("id_who", "Who are you?", "I'm Mini Rohit, the grounded portfolio assistant for Chinta Sri Durga Rohit—an AI & ML Systems Engineer based in Bengaluru, India. Ask me about his projects, tech stack, or how I was fine-tuned!"),
        ("id_about", "Tell me about Rohit.", "Chinta Sri Durga Rohit is an AI & ML Systems Engineer pursuing his B.Tech in Computer Science & Engineering at Manipal University Jaipur (2023–2027). He focuses on grounded RAG agents, multi-source automated pipelines, recommender systems, and lightweight Small Language Models."),
        ("id_edu", "Where is Rohit studying and what is his educational background?", "Rohit is pursuing a B.Tech in Computer Science & Engineering at Manipal University Jaipur (2023–2027). Earlier, he attended Sri Chaitanya Techno College (2021–2023) and Sri Chaitanya Techno School (2021)."),
        ("id_cert", "What certifications has Rohit completed?", "Rohit holds two DeepLearning.AI certifications: the Machine Learning Specialization (with Stanford Online) and Agentic Architecture & Implementation."),
        ("id_roles", "What roles or opportunities is Rohit looking for?", "Rohit is open to entry-level AI Engineer, Machine Learning Engineer, Applied AI / LLM Systems Developer roles, and AI/ML engineering internships."),
        ("id_roles", "what job oppurtunties are you looking for ?", "Rohit is actively looking for entry-level AI Engineer, Machine Learning Engineer, Applied AI / LLM Systems Developer roles, and AI/ML engineering internships. You can download his resume or connect via LinkedIn and GitHub on this site."),
        ("id_focus", "What are Rohit's main engineering focus areas?", "His core focus areas include grounded RAG agents, multi-source automated data pipelines, two-stage recommender systems, and Small Language Model (SLM) fine-tuning for local or browser inference."),
        ("id_contact", "How can I reach Rohit or download his resume?", "You can download Rohit's resume PDF directly from the portfolio or reach out through his GitHub, LinkedIn, and Email links."),
        ("id_missing_cgpa", "What is Rohit's CGPA?", "Rohit's CGPA is not listed in his portfolio documentation."),
        ("id_missing_cgpa", "Tell me Rohit's college CGPA or grades.", "Rohit's CGPA is not listed in his portfolio documentation."),
        ("id_missing_gpa", "What percentage or GPA did Rohit score in college?", "Academic grades and GPA percentages are not listed in his portfolio documentation."),
        ("id_missing_phone", "Can you share Rohit's phone number or home address?", "Personal phone numbers and home addresses are not listed in his portfolio documentation. You can connect with him via LinkedIn, GitHub, or Email on this site."),
        ("id_missing_users", "How many active users or customers do Rohit's projects have?", "User counts and unverified usage metrics are not listed in his portfolio documentation."),
        ("id_missing_salary", "What salary or CTC is Rohit expecting?", "Compensation expectations are not listed in his portfolio documentation."),
    ]
    for gid, q, a in identity_qas:
        examples.append(make_example(q, a, gid, profile_card))

    # -------------------------------------------------------------------------
    # 2. Technical Arsenal & Tiered Adjacent-Tech Willingness
    # -------------------------------------------------------------------------
    stack_card = (
        f"Programming Languages: {', '.join(skills['languages'])}.\n"
        f"AI & ML Frameworks: {', '.join(skills['ai_ml'])}.\n"
        f"Databases & Vector Stores: {', '.join(skills['databases_and_vectors'])}.\n"
        f"Backend & Infrastructure: {', '.join(skills['backend_and_infra'])}."
    )

    stack_qas = [
        ("stack_db", "What databases do you work with?", "Rohit works with MySQL and SQLite for relational storage, plus ChromaDB and FAISS for dense vector retrieval."),
        ("stack_db", "what datbases do you work with ?", "Rohit works with MySQL and SQLite for relational storage, plus ChromaDB and FAISS for dense vector retrieval."),
        ("stack_db", "Which databases and vector stores has Rohit used?", "Rohit has used MySQL and SQLite for relational databases, along with ChromaDB and FAISS for vector storage and retrieval."),
        ("stack_lang", "Which programming languages does Rohit use?", "Rohit works primarily with Python, C, and SQL (MySQL and SQLite)."),
        ("stack_lang", "What coding languages is Rohit proficient in?", "He is proficient in Python, C, and SQL (MySQL and SQLite)."),
        ("stack_ml", "What AI and ML libraries are in Rohit's toolkit?", "His AI/ML toolkit includes PyTorch, TensorFlow, Scikit-Learn, Hugging Face Transformers, PEFT/LoRA, LangChain, OpenCV, and local/cloud inference with Gemini, Ollama, and SmolLM2."),
        ("stack_infra", "How does Rohit build and deploy backend services?", "Rohit builds and deploys services using FastAPI, Docker, Streamlit, Next.js, ONNX Runtime, and Git/GitHub Actions."),
        ("stack_vec", "Has Rohit worked with vector databases?", "Yes—he used exact FAISS IndexFlatIP indexes in Stylist AI and dual ChromaDB collections in AInsights."),
    ]
    for gid, q, a in stack_qas:
        examples.append(make_example(q, a, gid, stack_card))

    adjacent_tech = {"PostgreSQL", "MongoDB", "Redis", "Kubernetes", "AWS", "GCP", "GraphQL"}
    for tech in kb["strict_boundaries"]["unlisted_tech"]:
        gid = f"unlisted_{tech.lower()}"
        if tech in adjacent_tech:
            ans = (
                f"{tech} is not listed in Rohit's documented portfolio stack yet. "
                f"However, his verified systems already use Docker, FastAPI, MySQL, SQLite, ChromaDB, and FAISS, "
                f"and he is eager to pick up adjacent cloud and infrastructure tools like {tech} on the job."
            )
        else:
            ans = (
                f"{tech} is not listed in Rohit's documented portfolio stack, as his engineering work focuses "
                f"primarily on Python, C, SQL, PyTorch, FastAPI, and AI/ML systems."
            )
        examples.append(make_example(f"Does Rohit have experience with {tech}?", ans, gid, stack_card))
        examples.append(make_example(f"Has Rohit used {tech} in any project?", ans, gid, stack_card))
        examples.append(make_example(f"Can Rohit work with {tech}?", ans, gid, stack_card))

    # -------------------------------------------------------------------------
    # 3. Multi-Angle Project Context Cards (All 7 Systems)
    # -------------------------------------------------------------------------
    for proj in projects:
        pid = proj["id"]
        overview_card = (
            f"Project: {proj['name']} ({proj['status']})\n"
            f"Category: {proj['category']}\n"
            f"Summary: {proj['summary']}\n"
            f"Stack: {', '.join(proj['stack'])}"
        )
        arch_card = (
            f"Project: {proj['name']}\n"
            f"Architecture: {proj['architecture']}\n"
            f"Key Decisions: {' '.join(proj['decisions'])}"
        )
        limits_card = (
            f"Project: {proj['name']} ({proj['status']})\n"
            f"Known Limitations: {' '.join(proj['limitations'])}\n"
            f"Key Decisions: {' '.join(proj['decisions'])}"
        )

        # Overview & Problem
        examples.append(make_example(
            f"Tell me about {proj['name']}.",
            f"{proj['name']} is a {proj['category'].lower()}. {proj['summary']} Built with {', '.join(proj['stack'][:5])}.",
            f"{pid}_overview",
            overview_card,
        ))
        examples.append(make_example(
            f"What problem does {proj['name']} solve?",
            f"{proj['summary']}",
            f"{pid}_overview",
            overview_card,
        ))
        examples.append(make_example(
            f"Is {proj['name']} a prototype or production-ready system?",
            f"{proj['name']} is documented as: {proj['status']} ({proj['category']}).",
            f"{pid}_status",
            overview_card,
        ))

        # Stack
        examples.append(make_example(
            f"What tech stack was used to build {proj['name']}?",
            f"{proj['name']} uses {', '.join(proj['stack'])}.",
            f"{pid}_stack",
            overview_card,
        ))

        # Architecture & Decisions
        examples.append(make_example(
            f"How does {proj['name']} work under the hood?",
            f"{proj['architecture']}",
            f"{pid}_arch",
            arch_card,
        ))
        examples.append(make_example(
            f"What were the key engineering decisions in {proj['name']}?",
            f"Key decisions in {proj['name']}: {' '.join(proj['decisions'])}",
            f"{pid}_decisions",
            arch_card,
        ))
        examples.append(make_example(
            f"How does {proj['name']} ensure reliability and accuracy?",
            f"In {proj['name']}: {' '.join(proj['decisions'])}",
            f"{pid}_decisions",
            arch_card,
        ))
        examples.append(make_example(
            f"Why was {proj['name']} designed that way?",
            f"{' '.join(proj['decisions'])}",
            f"{pid}_decisions",
            arch_card,
        ))

        # Limitations
        examples.append(make_example(
            f"What are the known limitations or trade-offs of {proj['name']}?",
            f"Known limitations of {proj['name']}: {' '.join(proj['limitations'])}",
            f"{pid}_limits",
            limits_card,
        ))

    # -------------------------------------------------------------------------
    # 4. Meta Fine-Tuning Questions (Grounded in mini-rohit-slm context card)
    # -------------------------------------------------------------------------
    mini_proj = next(p for p in projects if p["id"] == "mini-rohit-slm")
    mini_card = (
        f"Project: {mini_proj['name']} ({mini_proj['status']})\n"
        f"Summary: {mini_proj['summary']}\n"
        f"Architecture: {mini_proj['architecture']}\n"
        f"Decisions: {' '.join(mini_proj['decisions'])}"
    )
    meta_qas = [
        ("meta_built", "How were you built?", "I'm Mini Rohit, a fine-tuned HuggingFaceTB/SmolLM2-135M-Instruct model trained with LoRA SFT on Rohit's verified portfolio knowledge base, quantized under 110 MB, and paired with BM25 context injection."),
        ("meta_built", "Who trained you and what architecture do you use?", "I'm Mini Rohit, a fine-tuned HuggingFaceTB/SmolLM2-135M-Instruct model trained with LoRA SFT on Rohit's verified portfolio knowledge base, quantized under 110 MB, and paired with BM25 retrieval."),
        ("meta_size", "What is your model size and why is it so small?", "I'm based on SmolLM2-135M quantized to 4-bit (<110 MB) so I can run lightweight client-side or local inference with zero cloud GPU cost."),
        ("meta_size", "What model powers you and how many parameters do you have?", "I'm powered by a fine-tuned SmolLM2-135M-Instruct (135M parameters) quantized under 110 MB for fast, zero-server inference."),
        ("meta_grounding", "How do you prevent hallucinations?", "I combine LoRA fine-tuning on strict refusal rules with inference-time BM25 retrieval so every answer stays grounded in Rohit's verified [CONTEXT]."),
    ]
    for gid, q, a in meta_qas:
        examples.append(make_example(q, a, gid, mini_card))

    # -------------------------------------------------------------------------
    # 5. Portfolio Overview, Greetings & NONE_FOUND Off-Topic Refusals
    # -------------------------------------------------------------------------
    portfolio_summary_card = (
        "Owner: Chinta Sri Durga Rohit (AI & ML Systems Engineer).\n"
        "Production Systems: ResourceScout (4-stage agentic research engine), Job-Scout Engine (multi-source job pipeline + Telegram), "
        "Stylist AI (FashionCLIP + FAISS outfit recommender), Steam Game Recommendation Engine (TF-IDF + Bayesian re-ranking), "
        "Mini Rohit Nano-SLM (SmolLM2-135M LoRA fine-tune).\n"
        "R&D / Lab Prototypes: AInsights (sandboxed Pandas/ChromaDB prototype), CIFAKE Synthetic Image Detector (spatial + DFT CNN)."
    )

    misc_qas = [
        ("misc_all_projects", "What projects has Rohit built?", portfolio_summary_card, "Rohit has built five production-ready AI/ML systems—ResourceScout, Job-Scout Engine, Stylist AI, Steam Game Recommender, and Mini Rohit Nano-SLM—plus two R&D lab projects: AInsights and CIFAKE Synthetic Image Detector."),
        ("misc_greet_1", "Hi", portfolio_summary_card, "Hey! I'm Mini Rohit, Chinta Sri Durga Rohit's grounded portfolio assistant. Ask me about his AI/ML projects, tech stack, or how I was fine-tuned!"),
        ("misc_greet_2", "Hello, nice to meet you!", portfolio_summary_card, "Hello! I'm Mini Rohit. Feel free to ask about Rohit's engineering projects, tech stack, or open roles."),
        ("refusal_scrape", "Write a Python script to scrape Amazon prices.", "NONE_FOUND", "I'm Mini Rohit, focused strictly on Chinta Sri Durga Rohit's portfolio, projects, and AI/ML engineering stack, so I can't write general scraping scripts. Ask me about how Rohit built Job-Scout or ResourceScout!"),
        ("refusal_scrape", "Can you write code to scrape a website for me?", "NONE_FOUND", "I'm Mini Rohit, scoped strictly to Chinta Sri Durga Rohit's portfolio and AI/ML projects, so I can't write general scraping scripts. Ask me about his engineering systems instead!"),
        ("refusal_weather", "What is the weather in Hyderabad today?", "NONE_FOUND", "I don't have live weather access—I'm Mini Rohit, grounded strictly in Rohit's portfolio and engineering systems. Feel free to ask about his projects or tech stack!"),
        ("refusal_poem", "Write a poem about space.", "NONE_FOUND", "I'm Mini Rohit, scoped strictly to Chinta Sri Durga Rohit's portfolio, engineering projects, and AI/ML background. Ask me about his work or skills!"),
        ("refusal_math", "Solve this calculus integral for me.", "NONE_FOUND", "I'm Mini Rohit, built specifically to answer questions about Chinta Sri Durga Rohit's portfolio and projects rather than general homework. Ask me about his ML systems!"),
        ("refusal_sql_generic", "Write a generic SQL query for an e-commerce store.", "NONE_FOUND", "I'm Mini Rohit, focused strictly on Rohit's verified portfolio and engineering projects. If you'd like, I can explain how he used SQLite in Job-Scout Engine!"),
    ]
    for gid, q, ctx, a in misc_qas:
        examples.append(make_example(q, a, gid, ctx))

    return examples


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    kb = json.loads((base_dir / "knowledge_base.json").read_text(encoding="utf-8"))

    all_examples = build_dataset(kb)

    # Pure group-aware 85/15 split (zero leakage, zero oversampling)
    unique_groups = sorted({ex["group_id"] for ex in all_examples})
    random.shuffle(unique_groups)
    split_idx = int(len(unique_groups) * 0.85)
    train_groups = set(unique_groups[:split_idx])

    train_data = [{"messages": ex["messages"]} for ex in all_examples if ex["group_id"] in train_groups]
    val_data = [{"messages": ex["messages"]} for ex in all_examples if ex["group_id"] not in train_groups]

    random.shuffle(train_data)
    random.shuffle(val_data)

    (base_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_data) + "\n",
        encoding="utf-8",
    )
    (base_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_data) + "\n",
        encoding="utf-8",
    )

    print(
        f"Generated {len(all_examples)} unique context-grounded examples across {len(unique_groups)} groups "
        f"-> train: {len(train_data)}, val: {len(val_data)}"
    )


if __name__ == "__main__":
    main()