"""Quick live verification script for NLM UMLS UTS API + SQLite cache."""

from __future__ import annotations

import time

from medlight_graphrag.umls_client import UMLSClient


def main() -> None:
    client = UMLSClient()
    term = "Myocardial Infarction"

    t0 = time.perf_counter()
    res1 = client.lookup_term(term)
    t1_ms = (time.perf_counter() - t0) * 1000.0

    t2 = time.perf_counter()
    res2 = client.lookup_term(term)
    t2_ms = (time.perf_counter() - t2) * 1000.0

    print("=== LIVE UMLS RESULT ===")
    if res1 is None:
        print("[ERROR] Gagal mengambil data dari UMLS API. Cek UMLS_API_KEY di .env atau koneksi internet.")
        return

    print("CUI             :", res1.cui)
    print("Preferred Name  :", res1.preferred_name)
    print("Semantic Types  :", res1.semantic_types)
    print("Definition      :", (res1.definition[:180] + "...") if res1.definition else "(tidak ada)")
    print("Relations (top3):", res1.relations[:3])
    print(f"Lookup 1 (API)  : {t1_ms:.1f} ms")
    print(f"Lookup 2 (Cache): {t2_ms:.2f} ms (matched={res2 is not None and res2.cui == res1.cui})")
    print("Telemetry       :", client.telemetry.summarize()["totals"])


if __name__ == "__main__":
    main()
