# Outline Presentasi Bimbingan Dosen: MedLight-GraphRAG (8 Slide)

> **File Referensi:** Dokumen ini siap disalin langsung ke PowerPoint / Google Slides / Beamer untuk presentasi ke dosen pembimbing. Seluruh angka bersumber dari eksperimen terverifikasi di klaster HPC Slurm `mahoni01` (`NVIDIA A100-SXM4-40GB`, `Qwen/Qwen3-32B-AWQ`).

---

## Slide 1 — Judul & Motivasi Riset
**Judul:** *MedLight-GraphRAG: Graph RAG Medis Hemat Token dan Berbasis Bukti Tiga Tingkat*
- **Konteks:** LLM di bidang medis tidak boleh berhalusinasi dan wajib menyertakan bukti yang dapat diaudit klinisi (*evidence provenance*).
- **Dilema 2 Paper Rujukan:**
  - **MedGraphRAG (ACL 2025):** Kuat di keamanan & ketertelusuran bukti 3 tingkat (Pasien $\leftrightarrow$ Buku Teks $\leftrightarrow$ UMLS), tetapi **boros token & lambat** (chunking pakai LLM, update mahal, 4+ panggilan LLM/kueri).
  - **LightRAG (HKU 2024):** Sangat **hemat token, cepat (2 panggilan LLM), dan update inkremental**, tetapi **agnostik domain** (tidak punya UMLS/buku teks, sinonim medis terpecah, 0% sitasi medis).
- **Tujuan Riset:** Menggabungkan *pipeline bukti 3 tingkat* MedGraphRAG dengan *efisiensi token & update inkremental* LightRAG melalui akselerasi memori HPC (**0 tambahan panggilan LLM**).

---

## Slide 2 — Diagram Arsitektur MedLight-GraphRAG

```mermaid
flowchart TD
    subgraph OFFLINE["FASE OFFLINE: Light-TripleGraph (Incremental Union)"]
        D1["Dokumen Medis Baru (Tier-1)"] --> CH["1. Zero-LLM Clinical Semantic Chunking\n(Tajuk Klinis + Lembah Kosinus, 0 tok LLM)"]
        CH --> EXT["2. Ekstraksi Paralel 8-Worker (Prompt P1)\nEntitas (Kv,Vv), Relasi (Ke,Ve) & 9 Clinical Tags"]
        EXT --> DEDUP["3. UMLS CUI-Anchored Deterministic Dedup\n(Live NLM UMLS API + Cache SQLite 3.16 ms)"]
        DEDUP --> LINK["4. Penautan Graf 3 Tingkat\nTier-1 Kasus <-> Tier-2 125K-427K Buku Teks <-> Tier-3 UMLS"]
        LINK --> IDX["5. Hybrid Index BM25 + Dense (MedCPT+SapBERT) RRF\n+ Incremental Union (0 Rebuild Tier-2)"]
    end

    subgraph ONLINE["FASE ONLINE: Light-U-Retrieval (Konstan 2 Panggilan LLM)"]
        Q["Pertanyaan Klinis (q)"] --> C1["LLM Call 1 (Prompt P3, <100 tok)\nLow-Level & High-Level Keywords + Clinical Tags"]
        C1 --> TD["Top-Down: Hybrid BM25+Dense RRF\n(9 Tag Super-Nodes, Kv, Ke)"]
        TD --> SIB["Full Sibling-Chunk Recovery (Tier-1)\n+ Query-Time Live UMLS Multi-Hop Bridge"]
        SIB --> PPR["Bottom-Up 2-Hop Personalized PageRank\n(Tier-3 -> Tier-2 -> Tier-1, alpha=0.85)"]
        PPR --> GATE["MedCPT-Cross-Encoder Reranking\n+ Adaptive Relevance Gating (sigma >= 0.50)"]
        GATE --> PACK["Strict Token Packer (<= B_max)\n+ Short-Alias Mapping [E1]..[En]"]
        PACK --> C2["LLM Call 2 (Task-Adaptive P4)\nRingkas (MCQ/Verifikasi) | Terstruktur (Esai)"]
        C2 --> VER["Ekspansi [E1]->[T1/T2/T3:ID]\n+ Zero-Hallucination Citation Verifier"]
    end

    IDX -.-> TD
```

---

## Slide 3 — 7 Inovasi & Perubahan Utama yang Kita Lakukan
1. **Zero-LLM Clinical Semantic Chunking:** Mengganti *LLM chunking* MedGraphRAG dengan pemecahan berbasis tajuk klinis + penurunan kosinus embedding biomedis (**0 token LLM**).
2. **UMLS CUI-Anchored Deterministic Deduplication:** Penyatuan sinonim klinis deterministik lewat API resmi NLM UMLS + cache SQLite (`3.484 ms` $\to$ `3,16 ms`), hanya pakai LLM fallback (`P2`) di zona ambigu.
3. **Hybrid BM25 + Dense RRF di Memori HPC:** Ensemble `MedCPT + SapBERT` (100% di GPU) dipadukan dengan `BM25` untuk istilah klinis eksak (kode gen, obat, dosis) pada 100% 18 buku teks medis (`125.847` chunk $\to$ sedang diekspansi ke `427K`).
4. **Full Sibling-Chunk Recovery + Query-Time UMLS Multi-Hop Bridge:** Menjaga abstrak studi primer utuh hingga *Results/Conclusion*, serta menyuntikkan definisi & jembatan relasi UMLS secara *live* saat kueri.
5. **Adaptive Neural Relevance Gating (CRAG-style):** Memangkas potongan buku teks distraktor ($\sigma(\text{MedCPT}) < 0{,}50$) sebelum masuk prompt LLM.
6. **Short-Alias Citation Mapping (`[E1]..[En]`) + Citation Verifier:** Menghilangkan salah ketik ID hash panjang sehingga *Citation Precision* melonjak ke **87,5%–100,0%**, sambil tetap menangkap alias palsu secara deterministik.
7. **Task-Adaptive Synthesis (Tetap 2 Panggilan LLM):** Otomatis memilih keluaran ringkas untuk soal pilihan ganda/verifikasi dan esai klinis terstruktur untuk *long-form QA* (`BioASQ`).

---

## Slide 4 — Perbandingan Arsitektur: LightRAG vs MedGraphRAG vs MedLight-GraphRAG

| Dimensi | **LightRAG** | **MedGraphRAG** | **MedLight-GraphRAG (Ours)** |
| :--- | :--- | :--- | :--- |
| Segmentasi | Fixed-size window | LLM-based (boros token) | **Zero-LLM Clinical Semantic Chunking** |
| Struktur Graf | 1-Tier datar $(K,V)$ | 3-Tier (Pasien–Buku–UMLS) | **Light-TripleGraph: 3-Tier + $(K,V)$ + 9 Tags** |
| Standarisasi Medis | Tidak ada | UMLS + LLM merging | **Live UMLS CUI Dedup + Multi-Hop Bridge** |
| Update Data Baru | Inkremental | Rebuild hierarki tag (mahal) | **Incremental Union (−63,7% s/d −87,5% tok, 0 rebuild)** |
| Panggilan LLM / Kueri | **2 calls** | **4+ calls ($O(L+2)$)** | **Konstan 2 calls** (+ Hybrid RRF, PPR, Neural Gate) |
| Audit Sitasi | Tidak ada | Sitasi graf tanpa verifier | **Short-Alias Mapping + Deterministic Verifier** |

---

## Slide 5 — Hasil Empiris Utama (`Qwen3-32B-AWQ`, A100-40GB, `B=2000`)

| Benchmark | Naive RAG | LightRAG | MedGraphRAG | **MedLight `v1.5.0`** | Efisiensi vs MedGraphRAG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MedQA** ($N=200$) | 77,5% (Cit 0%) | 81,0% (Cit 0%) | 73,5% (Cit 26,8%) | **81,5%★** (Cit **87,5%★**) *(84,5% di B4000)* | **−38,0% tok**, **3,84× lebih cepat** |
| **MedMCQA** ($N=200$) | 59,5% (Cit 0%) | 61,5% (Cit 0%) | 61,0% (Cit 16,3%) | **62,5%★** (Cit **95,0%★**) | **−22,6% tok**, **3,42× lebih cepat** |
| **HealthFC** ($N=200$) | 56,5% (Cit 78%) | 59,5% (Cit 87,5%) | 54,5% (Cit 83,3%) | **62,5%★** (Cit **95,0%★**) | **−55,2% tok**, **4,14× lebih cepat** |
| **PubMedQA** ($N=200$) | 63,0% (Cit 85,5%) | 70,0% (Cit 91,5%) | 63,0% (Cit 44,5%) | **68,0% / 70,0%** (Cit **100,0%★**) | **−50,2% tok**, **3,33× lebih cepat** |
| **BioASQ** ($N=100$) | Cit 98,0% | Cit 95,0% | Cit 99,4% | **Cit 100,0%★** | **−37,4% tok**, **Judge: 89% Win vs MGR, 100% vs LightRAG, 99% vs Naive** |

- **Uji Signifikansi McNemar:** Unggul signifikan secara statistik pada MedQA vs MedGraphRAG ($p=0{,}0288$) dan PubMedQA vs Naive RAG ($p=0{,}0094$) maupun MedGraphRAG ($p=0{,}0288$).

---

## Slide 6 — Bukti Ablasi & Uji Pembaruan Inkremental
- **Studi Ablasi 7 Komponen (`PubMedQA` & `MedQA`):**
  - Penghapusan **Tier-3 UMLS** menurunkan akurasi `PubMedQA` terbesar (**−5,5%**), diikuti **Low-Level Keywords (−4,5%)**, **CUI Dedup (−2,5%)**, dan **Tag Hierarchy (−2,5%)**.
  - Penghapusan **Tier-2 Buku Teks** pada `MedQA` meruntuhkan *Citation Precision* dari `68,9%` $\to$ `40,8%` (−28,1%), dan penghapusan **Neural Reranker** menurunkan akurasi `−2,5%`.
- **Uji Pembaruan Inkremental (+10%, +25%, +50% dokumen baru):**
  - Hemat **87,5%** (+10%), **76,6%** (+25%), dan **63,7%** (+50%) token pengindeksan dibanding *full rebuild*, dengan **0 kali rebuild** pada *Static RepoGraph* Tier-2.

---

## Slide 7 — Kelebihan, Kekurangan, dan Solusi MedLight-GraphRAG

### A. Kelebihan Utama (Strengths)
1. **Dominasi Pareto (*Best of Both Worlds*):** Meraih akurasi #1 pada MedQA, MedMCQA, HealthFC, dan BioASQ Judge sambil memangkas **22,6%–55,2% token** dan mempercepat latensi **1,3×–4,14×** dibanding MedGraphRAG.
2. **Ketertelusuran Bukti Medis Mendekati Sempurna:** *Citation Precision* **87,5%–100,0%** (termasuk **100%** di PubMedQA & BioASQ) dibandingkan **0%** pada Naive RAG & LightRAG di soal ujian klinis.
3. **Skalabel untuk Korpus Dinamis:** Pembaruan dokumen baru berjalan $O(|\Delta D|)$ dengan penghematan hingga **87,5% token** tanpa menyentuh korpus buku teks Tier-2.
4. **100% Open-Weight & Patuh Privasi (*On-Premise*):** Berjalan lokal di klaster HPC Slurm (0 biaya API eksternal, aman untuk data kesehatan sensitif).

### B. Kekurangan Jujur & Solusi Konkretnya (Limitations & Solutions)

| No | Kekurangan / Keterbatasan Saat Ini | Akar Masalah | Solusi (Sedang Berjalan & Rencana Lanjutan) |
| :---: | :--- | :--- | :--- |
| **1** | **Evaluasi terverifikasi saat ini masih pada subset `pilot` ($N=100\text{--}200$) & Tier-2 125K buku teks** | Keterbatasan waktu iterasi awal dan ketiadaan dump publik mentah `MedC-K`. | **Sedang berjalan di Slurm (`35143`–`35145`):** Ekspansi Tier-2 ke **`427K` chunk** (`Textbooks + StatPearls/Guidelines`) + **100% Full Test Split pada 6 benchmark** (termasuk **`MMLU-Med` 1.089**). |
| **2** | **Konsumsi token kueri lebih tinggi dari `Naive RAG` / `LightRAG` pada soal MCQ tanpa dokumen (`MedQA`/`MedMCQA`)** | `LightRAG` hampir tidak menyertakan bukti eksternal (`CitPrec 0%`), sedangkan MedLight selalu menyertakan bukti buku teks + UMLS untuk auditabilitas. | **Adaptive Confidence Gating** (sudah aktif di `v1.5.0`) + pengembangan **Dynamic Token Budget ($B_{\max}$ adaptif)** berdasarkan tingkat ketidakpastian kueri (*query entropy*). |
| **3** | **Evaluasi baru memakai 1 tulang punggung LLM (`Qwen3-32B-AWQ`) & *Same-Family Judge* di BioASQ** | Batasan kuota QOS `a100_1gpu` (1×A100-40GB). | Menjalankan validasi silang pada keluarga model berbeda (**`Qwen2.5-72B-AWQ`** / **`MedGemma-27B`**) dan memakai **Cross-Family Judge** untuk menghapus *self-preference bias*. |
| **4** | **Belum diuji pada Rekam Medis Elektronik (EHR) rumah sakit riil seperti `MIMIC-IV`** | `MIMIC-IV` membutuhkan persetujuan *credentialed access* PhysioNet & sertifikasi CITI. | Menggunakan abstrak klinis publik (`PubMedQA`, `HealthFC`, `BioASQ`) untuk reproduksibilitas terbuka, serta mengajukan akses **MIMIC-IV** / validasi dokter spesialis sebagai *future work*. |
| **5** | **Graf Tier-2 masih berupa indeks hibrida + jembatan relasi UMLS saat kueri (belum ekstraksi triplet LLM atas 427K chunk)** | Ekstraksi LLM atas 427K chunk memakan ratusan juta token & ratusan jam GPU. | Memperkaya **Deterministic UMLS MRREL Subgraph** (menautkan entitas antar-chunk Tier-2 secara offline menggunakan kamus UMLS lokal dengan **0 token LLM**). |
| **6** | **Sedikit penurunan akurasi `PubMedQA` dari `70,0%` (`v1.4`) $\to$ `68,0%` (`v1.5`) saat *relevance gating* aktif** | Threshold $\sigma=0{,}50$ terkadang memangkas bukti kontekstual sekunder yang membantu pembedaan `Yes` vs `Maybe`. | Kalibrasi **Task-Specific Gating Threshold** (lebih longgar $\tau=0{,}35$ untuk tugas dengan dokumen Tier-1 seperti `PubMedQA`, lebih ketat $\tau=0{,}55$ untuk MCQ *open-book* `MedQA`/`MedMCQA`). |

---

## Slide 8 — Status Saat Ini & Langkah Berikutnya (Roadmap)
- **Selesai 100%:**
  - Implementasi penuh codebase **MedLight-GraphRAG `v1.5.0`** + 9/9 unit tests lolos + verifikasi Live UMLS API.
  - Evaluasi lengkap 5 benchmark (`pilot`), 7 ablasi, sapuan Pareto `B1000–B8000`, uji stres inkremental, dan BioASQ LLM-as-a-Judge.
  - Dokumentasi lengkap di `docs/LIVING_DOCUMENT.md` (`v2.3.0`) dan draf awal manuskrip LaTeX Bahasa Indonesia (`paper/main.tex`).
- **Sedang Berjalan di HPC Slurm (`mahoni01`):**
  - Job `35143`: Pembangunan Cache Tier-2 `427K` (`Textbooks + StatPearls/Guidelines`).
  - Job `35144` & `35145`: Evaluasi **100% Full Test Split pada 6 Benchmark MedGraphRAG** (`MedQA 1.273`, `PubMedQA 1.000`, `MMLU-Med 1.089`, `HealthFC 1.235`, `BioASQ Full`, `MedMCQA 4.183`).
- **Target Setelah Job Full Selesai:**
  - Uji Cross-Family Judge / model kedua (`MedGemma-27B` / `Qwen2.5-72B`), pembaruan seluruh tabel & grafik final di `paper/main.tex`, dan review akhir menuju publikasi.
