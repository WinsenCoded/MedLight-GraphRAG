# Data & Verified Experiment Results Manifest

Folder ini menyimpan salinan bersih dataset evaluasi yang digunakan oleh **MedLight-GraphRAG** beserta dokumentasi sumber penuh untuk reproduksibilitas 100%.

---

## 1. Benchmark Evaluasi yang Disertakan Langsung di GitHub (`data/benchmarks/`)

| File | Benchmark | Sumber Hugging Face | Split | Jumlah Soal | Ukuran |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `medqa_pilot_200.jsonl` | **MedQA-USMLE** | `GBaker/MedQA-USMLE-4-options` | `test` | 200 (Full: 1.273) | 189 KB |
| `pubmedqa_pilot_200.jsonl` | **PubMedQA** | `qiaojin/PubMedQA` (`pqa_labeled`) | `train` | 200 (Full: 1.000) | 309 KB |
| `medmcqa_pilot_200.jsonl` | **MedMCQA** | `openlifescienceai/medmcqa` | `validation` | 200 (Full: 4.183) | 59 KB |
| `healthfc_pilot_200.jsonl` | **HealthFC (PUBHEALTH)** | `ImperialCollegeLondon/health_fact` | `test` | 200 (Full: 1.235) | 932 KB |
| `bioasq_pilot_100.jsonl` | **BioASQ** | `kroshan/BioASQ` | `validation` | 100 (Full split) | 214 KB |
| `mmlu_med_full_1089.jsonl` | **MMLU-Med (6 subjek medis)** | `cais/mmlu` | `test` | **1.089 (100% Full)** | 616 KB |

---

## 2. Korpus Pengetahuan Tier-2 & Tier-3 (Tidak Di-push karena Ukuran >5 GB)

Karena batas ukuran file GitHub (`100 MB/file`), indeks vektor biner (`data/cache/`, ~5 GB) dan bobot model (`hf_cache/`) di-ignore oleh `.gitignore`, namun 100% terbuka dan dapat dibangun ulang otomatis dengan 1 perintah:

- **Tier-2 Expanded Clinical Corpus (`551.349` potongan klinis, 1.536-dim `MedCPT + SapBERT` + `BM25`):**
  1. `MedRAG/textbooks` (100% 18 buku teks kedokteran USMLE): **125.847 chunk**
  2. `HanyangMed/statpearls` (100% monograf klinis NCBI StatPearls): **425.502 chunk**
  - Perintah bangun ulang:
    ```bash
    python scripts/build_full_tier2_cache.py --out-dir data/cache/tier2_expanded --corpora textbooks statpearls
    ```
- **Tier-3 Controlled Medical Ontology:**
  - **Live NLM UMLS UTS REST API** (`https://uts-ws.nlm.nih.gov/rest`), memerlukan `UMLS_API_KEY` pribadi di file lokal `.env` (lihat `.env.example`; `.env` tidak pernah di-commit).

---

## 3. Bukti Audit Hasil Eksperimen (`results/runs/`)

Seluruh hasil evaluasi per soal (`*_predictions.jsonl`) dan ringkasan metrik (`*_summary.json`, `incremental_stress_test.json`, `bioasq_judge*_summary.json`) disertakan langsung di `results/runs/` agar siapa pun (termasuk dosen pembimbing/reviewer) dapat memverifikasi ulang seluruh angka akurasi, *Citation Precision*, konsumsi token, dan uji statistik McNemar secara independen:

```bash
python scripts/run_incremental_and_stats.py --budget-filter B2000
```
