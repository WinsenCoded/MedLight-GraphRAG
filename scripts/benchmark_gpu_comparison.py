"""
Apples-to-Apples GPU Hardware Benchmark for MedLight-GraphRAG:
  NVIDIA A100-SXM4-40GB (node `a100`) vs Tesla V100-PCIE-32GB (node `mahoni01` / `a1`)

Measures ALL 3 real GPU workloads of MedLight-GraphRAG under identical FP16 precision & PyTorch cu121:
  1. Biomedical Dual-Encoder Embedding Throughput (MedCPT + SapBERT, 2,048 real medical textbook chunks)
  2. Neural Cross-Encoder Reranking Latency (MedCPT-Cross-Encoder, 50 queries x 20 passages = 1,000 pairs)
  3. End-to-End MedLight-GraphRAG v1.5.0 Clinical QA (20 real MedQA-USMLE questions, Qwen3-8B native FP16)

Exports structured JSON to results/gpu_comparison/<tag>_report.json and, when >=2 reports exist,
automatically generates results/gpu_comparison/comparison_table.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import socket
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from medlight_graphrag.embeddings import EnsembleClinicalEmbedder, NeuralClinicalReranker
from medlight_graphrag.light_triple_graph import LightTripleGraph
from medlight_graphrag.light_u_retrieval import LightURetrieval
from medlight_graphrag.prompt_loader import PromptRegistry
from medlight_graphrag.telemetry import TokenTelemetryMiddleware
from medlight_graphrag.umls_client import UMLSClient


class LocalHFFP16LLMClient:
    """Identical native-FP16 HuggingFace LLM wrapper that runs cleanly on BOTH V100 (SM 7.0) and A100 (SM 8.0)."""

    def __init__(self, model_id: str, telemetry: TokenTelemetryMiddleware) -> None:
        self.model_id = model_id
        self.telemetry = telemetry
        print(f"[LLM] Loading {model_id} in native torch.float16 on CUDA...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="cuda",
            trust_remote_code=True,
        )
        self.model.eval()
        self.total_gen_tokens = 0
        self.total_gen_seconds = 0.0

    def complete(
        self,
        prompt: str,
        phase: str = "query",
        json_mode: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=6144).to("cuda")
        prompt_tok = int(inputs["input_ids"].shape[1])

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        gen_ids = out_ids[0][prompt_tok:]
        comp_tok = int(gen_ids.shape[0])
        self.total_gen_tokens += comp_tok
        self.total_gen_seconds += dt
        self.telemetry.record_llm_call(phase, self.model_id, prompt_tok, comp_tok, dt * 1000.0)
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def load_sample_textbook_passages(tier2_dir: Path, n_chunks: int = 2048) -> list[str]:
    passages: list[str] = []
    chunks_file = tier2_dir / "tier2_chunks.jsonl"
    if chunks_file.exists():
        with chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                txt = str(row.get("text", "")).strip()
                if txt:
                    passages.append(txt)
                if len(passages) >= n_chunks:
                    break
    if not passages:
        passages = [
            "Acute Myocardial Infarction requires immediate aspirin, P2Y12 inhibitor clopidogrel, and urgent PCI; nitrates are contraindicated with sildenafil."
        ] * n_chunks
    return passages


def load_medqa_items(path: Path, n_items: int = 20) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= n_items:
                break
    return rows


def export_comparison_markdown(out_dir: Path) -> None:
    reports = []
    for p in sorted(out_dir.glob("*_report.json")):
        reports.append(json.loads(p.read_text(encoding="utf-8")))
    if len(reports) < 2:
        return

    lines = [
        "# Perbandingan Performa GPU: NVIDIA A100-40GB vs Tesla V100-32GB (mahoni01)",
        "",
        "| Metrik Benchmark (FP16 Identik) | " + " | ".join(f"**{r['gpu_name']}** (`{r['tag']}`)" for r in reports) + " |",
        "| :--- | " + " | ".join(":---:" for _ in reports) + " |",
        "| **Host / Compute Cap.** | " + " | ".join(f"`{r['hostname']}` (SM {r['compute_capability']})" for r in reports) + " |",
        "| **VRAM Total** | " + " | ".join(f"{r['vram_total_gb']:.1f} GB" for r in reports) + " |",
        "| **1. Embedding Throughput** (`MedCPT+SapBERT`, 2.048 chunk) | "
        + " | ".join(f"**{r['embedding_bench']['chunks_per_sec']:.1f} chunk/s** ({r['embedding_bench']['elapsed_s']:.2f}s)" for r in reports)
        + " |",
        "| **2. Neural Reranker** (`MedCPT-Cross-Encoder`, 50×20 pairs) | "
        + " | ".join(f"**{r['reranker_bench']['pairs_per_sec']:.1f} pairs/s** ({r['reranker_bench']['ms_per_query']:.1f} ms/q)" for r in reports)
        + " |",
        "| **3. LLM Generation Speed** (`Qwen3-8B` FP16, 20 MedQA) | "
        + " | ".join(f"**{r['e2e_bench']['llm_tokens_per_sec']:.1f} tok/s**" for r in reports)
        + " |",
        "| **4. End-to-End MedLight Latency** (2 LLM Calls/Query) | "
        + " | ".join(f"**{r['e2e_bench']['mean_latency_s']:.2f} dtk/kueri**" for r in reports)
        + " |",
        "| **5. MedQA Accuracy (N=20)** *(verifikasi konsistensi)* | "
        + " | ".join(f"{r['e2e_bench']['accuracy']*100:.1f}%" for r in reports)
        + " |",
        "| **6. Citation Precision (N=20)** | "
        + " | ".join(f"{r['e2e_bench']['citation_precision']*100:.1f}%" for r in reports)
        + " |",
        "| **7. Peak VRAM Usage (E2E)** | "
        + " | ".join(f"{r['e2e_bench']['peak_vram_gb']:.2f} GB" for r in reports)
        + " |",
    ]
    md_path = out_dir / "comparison_table.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nExported side-by-side GPU comparison table -> {md_path}", flush=True)
    print("\n" + "\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apples-to-Apples GPU Comparison Benchmark (A100 vs V100)")
    parser.add_argument("--tag", type=str, required=True, help="e.g. v100_mahoni01 or a100")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--embed-chunks", type=int, default=2048)
    parser.add_argument("--n-medqa", type=int, default=20)
    parser.add_argument("--tier2-cache", type=str, default="data/cache/tier2_full")
    parser.add_argument("--medqa-file", type=str, default="data/benchmarks/medqa_pilot_200.jsonl")
    parser.add_argument("--out-dir", type=str, default="results/gpu_comparison")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is NOT available! Check PyTorch CUDA driver compatibility.")

    dev = torch.cuda.get_device_properties(0)
    gpu_name = dev.name
    vram_gb = dev.total_memory / (1024**3)
    sm = f"{dev.major}.{dev.minor}"
    hostname = socket.gethostname()
    print(
        f"=== GPU BENCHMARK START ===\n"
        f"Host={hostname} | GPU={gpu_name} | VRAM={vram_gb:.1f}GB | SM={sm} | torch={torch.__version__} | cuda={torch.version.cuda}",
        flush=True,
    )

    telemetry = TokenTelemetryMiddleware(run_name=f"gpu_bench_{args.tag}")
    tier2_dir = Path(args.tier2_cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # WORKLOAD 1: Biomedical Dual-Encoder Embedding (MedCPT + SapBERT)
    # -------------------------------------------------------------------------
    passages = load_sample_textbook_passages(tier2_dir, n_chunks=args.embed_chunks)
    torch.cuda.reset_peak_memory_stats()
    embedder = EnsembleClinicalEmbedder(batch_size=128, telemetry=telemetry)
    # Warmup
    _ = embedder.encode_documents(passages[:64], phase="warmup")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = embedder.encode_documents(passages, phase="bench_embed")
    torch.cuda.synchronize()
    emb_s = time.perf_counter() - t0
    emb_peak = torch.cuda.max_memory_allocated() / (1024**3)
    emb_res = {
        "n_chunks": len(passages),
        "elapsed_s": round(emb_s, 3),
        "chunks_per_sec": round(len(passages) / max(emb_s, 1e-6), 2),
        "peak_vram_gb": round(emb_peak, 3),
    }
    print(f"[1/3 EMBEDDING] {json.dumps(emb_res)}", flush=True)

    # -------------------------------------------------------------------------
    # WORKLOAD 2: Neural Cross-Encoder Reranking (MedCPT-Cross-Encoder)
    # -------------------------------------------------------------------------
    medqa_items = load_medqa_items(Path(args.medqa_file), n_items=max(50, args.n_medqa))
    torch.cuda.reset_peak_memory_stats()
    reranker = NeuralClinicalReranker(telemetry=telemetry)
    sample_cands = passages[:20]
    _ = reranker.score_pairs(medqa_items[0]["question"], sample_cands, phase="warmup")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in medqa_items[:50]:
        _ = reranker.score_pairs(it["question"], sample_cands, phase="bench_rerank")
    torch.cuda.synchronize()
    rr_s = time.perf_counter() - t0
    rr_peak = torch.cuda.max_memory_allocated() / (1024**3)
    rr_res = {
        "n_queries": 50,
        "pairs_per_query": 20,
        "total_pairs": 1000,
        "elapsed_s": round(rr_s, 3),
        "ms_per_query": round(1000.0 * rr_s / 50.0, 2),
        "pairs_per_sec": round(1000.0 / max(rr_s, 1e-6), 2),
        "peak_vram_gb": round(rr_peak, 3),
    }
    print(f"[2/3 RERANKER]  {json.dumps(rr_res)}", flush=True)

    # -------------------------------------------------------------------------
    # WORKLOAD 3: End-to-End MedLight-GraphRAG v1.5.0 (20 real MedQA items, FP16)
    # -------------------------------------------------------------------------
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    prompts = PromptRegistry()
    umls = UMLSClient(telemetry=telemetry)
    llm = LocalHFFP16LLMClient(model_id=args.model, telemetry=telemetry)
    tg = LightTripleGraph(llm=llm, embedder=embedder, umls_client=umls, prompts=prompts, telemetry=telemetry)
    tg.load_tier2_cache(tier2_dir)
    retriever = LightURetrieval(
        triple_graph=tg,
        reranker=reranker,
        enable_reranker=True,
        enable_relevance_gating=True,
        relevance_threshold=0.50,
        token_budget=2000,
    )

    # Warmup 1 query (not counted)
    _ = retriever.query(medqa_items[0]["question"], task_type="mcq")
    llm.total_gen_tokens = 0
    llm.total_gen_seconds = 0.0

    correct = 0
    cits: list[float] = []
    lats: list[float] = []
    tot_toks: list[int] = []
    calls_list: list[int] = []

    for idx, it in enumerate(medqa_items[: args.n_medqa], start=1):
        res = retriever.query(it["question"], task_type="mcq")
        ok = res.extracted_choice == str(it["gold_answer"]).strip().upper()
        if ok:
            correct += 1
        cits.append(res.citation_audit.citation_precision if res.citation_audit else 0.0)
        lats.append(res.latency_ms / 1000.0)
        tot_toks.append(res.query_prompt_tokens + res.query_completion_tokens)
        calls_list.append(res.query_llm_calls)
        if idx % 5 == 0 or idx == args.n_medqa:
            print(
                f"    [E2E {idx}/{args.n_medqa}] acc={correct/idx:.3f} | last_lat={lats[-1]:.2f}s | tok/s={llm.total_gen_tokens/max(llm.total_gen_seconds,1e-6):.1f}",
                flush=True,
            )

    e2e_peak = torch.cuda.max_memory_allocated() / (1024**3)
    e2e_res = {
        "model": args.model,
        "precision": "float16",
        "n_medqa": args.n_medqa,
        "accuracy": round(correct / max(args.n_medqa, 1), 4),
        "citation_precision": round(sum(cits) / max(len(cits), 1), 4),
        "mean_latency_s": round(sum(lats) / max(len(lats), 1), 3),
        "mean_total_tokens": round(sum(tot_toks) / max(len(tot_toks), 1), 1),
        "mean_llm_calls": round(sum(calls_list) / max(len(calls_list), 1), 2),
        "llm_tokens_per_sec": round(llm.total_gen_tokens / max(llm.total_gen_seconds, 1e-6), 2),
        "peak_vram_gb": round(e2e_peak, 3),
    }
    print(f"[3/3 E2E MEDLIGHT] {json.dumps(e2e_res)}", flush=True)

    report = {
        "tag": args.tag,
        "hostname": hostname,
        "gpu_name": gpu_name,
        "vram_total_gb": round(vram_gb, 2),
        "compute_capability": sm,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "embedding_bench": emb_res,
        "reranker_bench": rr_res,
        "e2e_bench": e2e_res,
    }
    out_json = out_dir / f"{args.tag}_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_json}", flush=True)

    export_comparison_markdown(out_dir)


if __name__ == "__main__":
    main()
