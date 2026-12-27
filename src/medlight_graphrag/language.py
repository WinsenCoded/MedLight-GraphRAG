"""
Indonesian Clinical Language Support (Phase 1 Cross-Lingual Bridge).

Provides deterministic (0-LLM-call, <0.1ms) utilities for:
1. Automatic Indonesian vs English clinical text detection (`detect_language`).
2. High-precision Indonesian clinical abbreviation & common-term -> canonical English UMLS
   term expansion (`expand_indonesian_terms`, `lookup_indonesian_english_bridge`) so
   Indonesian clinical queries & Tier-1 notes deterministically ground to UMLS CUIs and
   551K English Tier-2 medical textbook/StatPearls chunks without extra LLM calls.
"""

from __future__ import annotations

import re
from typing import Literal

LanguageMode = Literal["en", "id", "auto"]
ResolvedLanguage = Literal["en", "id"]

# High-frequency Indonesian general & clinical function words
_ID_MARKERS: frozenset[str] = frozenset(
    {
        "apakah",
        "bagaimana",
        "mengapa",
        "kenapa",
        "berapakah",
        "pasien",
        "gejala",
        "penyakit",
        "pengobatan",
        "tatalaksana",
        "penanganan",
        "diagnosis",
        "dokter",
        "obat",
        "dosis",
        "efek",
        "samping",
        "kontraindikasi",
        "penyebab",
        "komplikasi",
        "pemeriksaan",
        "mengalami",
        "mengeluh",
        "keluhan",
        "riwayat",
        "tekanan",
        "darah",
        "demam",
        "batuk",
        "sesak",
        "napas",
        "nyeri",
        "dada",
        "kepala",
        "perut",
        "ginjal",
        "jantung",
        "paru",
        "hati",
        "otak",
        "yang",
        "dengan",
        "untuk",
        "pada",
        "dari",
        "atau",
        "tidak",
        "dapat",
        "bisa",
        "karena",
        "adalah",
        "merupakan",
        "sebagai",
        "terhadap",
        "tersebut",
        "antara",
        "selama",
        "setelah",
        "sebelum",
        "berusia",
        "tahun",
        "laki",
        "perempuan",
        "wanita",
        "pria",
        "anak",
        "dewasa",
        "lansia",
        "ibu",
        "hamil",
    }
)

# High-frequency Indonesian clinical acronyms -> (Indonesian full term, English canonical UMLS term)
INDONESIAN_CLINICAL_ABBREVIATIONS: dict[str, tuple[str, str]] = {
    "dbd": ("Demam Berdarah Dengue", "Dengue Hemorrhagic Fever"),
    "dhf": ("Demam Berdarah Dengue", "Dengue Hemorrhagic Fever"),
    "tbc": ("Tuberkulosis", "Tuberculosis"),
    "tb": ("Tuberkulosis", "Tuberculosis"),
    "tb paru": ("Tuberkulosis Paru", "Pulmonary Tuberculosis"),
    "dm": ("Diabetes Melitus", "Diabetes Mellitus"),
    "dm tipe 2": ("Diabetes Melitus Tipe 2", "Type 2 Diabetes Mellitus"),
    "dm tipe 1": ("Diabetes Melitus Tipe 1", "Type 1 Diabetes Mellitus"),
    "ht": ("Hipertensi", "Hypertensive Disease"),
    "ispa": ("Infeksi Saluran Pernapasan Akut", "Acute Respiratory Tract Infection"),
    "ppok": ("Penyakit Paru Obstruktif Kronis", "Chronic Obstructive Pulmonary Disease"),
    "ggk": ("Gagal Ginjal Kronis", "Chronic Kidney Disease"),
    "pgk": ("Penyakit Ginjal Kronis", "Chronic Kidney Disease"),
    "gga": ("Gagal Ginjal Akut", "Acute Kidney Injury"),
    "pjk": ("Penyakit Jantung Koroner", "Coronary Artery Disease"),
    "ima": ("Infark Miokard Akut", "Acute Myocardial Infarction"),
    "ska": ("Sindrom Koroner Akut", "Acute Coronary Syndrome"),
    "kad": ("Ketoasidosis Diabetikum", "Diabetic Ketoacidosis"),
    "isk": ("Infeksi Saluran Kemih", "Urinary Tract Infection"),
    "bblr": ("Berat Badan Lahir Rendah", "Low Birth Weight"),
    "kdk": ("Kejang Demam Kompleks", "Complex Febrile Seizure"),
    "kds": ("Kejang Demam Sederhana", "Simple Febrile Seizure"),
    "oat": ("Obat Anti Tuberkulosis", "Antitubercular Agents"),
    "oad": ("Obat Anti Diabetik", "Hypoglycemic Agents"),
    "kpd": ("Ketuban Pecah Dini", "Premature Rupture of Fetal Membranes"),
    "peb": ("Preeklampsia Berat", "Severe Preeclampsia"),
    "gjk": ("Gagal Jantung Kongestif", "Congestive Heart Failure"),
    "ad": ("Penyakit Alzheimer", "Alzheimer's Disease"),
    "bph": ("Hiperplasia Prostat Jinak", "Benign Prostatic Hyperplasia"),
    "hnp": ("Hernia Nukleus Pulposus", "Intervertebral Disc Displacement"),
    "oma": ("Otitis Media Akut", "Acute Otitis Media"),
    "omsk": ("Otitis Media Supuratif Kronis", "Chronic Suppurative Otitis Media"),
    "snh": ("Stroke Non Hemoragik", "Ischemic Stroke"),
    "sh": ("Stroke Hemoragik", "Hemorrhagic Stroke"),
    "sle": ("Lupus Eritematosus Sistemik", "Systemic Lupus Erythematosus"),
    "ra": ("Artritis Reumatoid", "Rheumatoid Arthritis"),
    "oa": ("Osteoartritis", "Osteoarthritis"),
}

# Common Indonesian clinical phrases -> canonical English UMLS term (deterministic zero-LLM bridge)
INDONESIAN_CLINICAL_PHRASES: dict[str, str] = {
    "demam berdarah dengue": "Dengue Hemorrhagic Fever",
    "demam berdarah": "Dengue Fever",
    "demam tifoid": "Typhoid Fever",
    "tipes": "Typhoid Fever",
    "tekanan darah tinggi": "Hypertensive Disease",
    "darah tinggi": "Hypertensive Disease",
    "hipertensi": "Hypertensive Disease",
    "kencing manis": "Diabetes Mellitus",
    "diabetes melitus": "Diabetes Mellitus",
    "gula darah tinggi": "Hyperglycemia",
    "gula darah rendah": "Hypoglycemia",
    "serangan jantung": "Acute Myocardial Infarction",
    "infark miokard akut": "Acute Myocardial Infarction",
    "gagal jantung": "Heart Failure",
    "penyakit jantung koroner": "Coronary Artery Disease",
    "sesak napas": "Dyspnea",
    "sesak nafas": "Dyspnea",
    "nyeri dada": "Chest Pain",
    "batuk berdarah": "Hemoptysis",
    "radang paru": "Pneumonia",
    "pneumonia": "Pneumonia",
    "tuberkulosis": "Tuberculosis",
    "asma bronkial": "Bronchial Asthma",
    "asma": "Asthma",
    "gagal ginjal kronis": "Chronic Kidney Disease",
    "penyakit ginjal kronis": "Chronic Kidney Disease",
    "gagal ginjal akut": "Acute Kidney Injury",
    "batu ginjal": "Nephrolithiasis",
    "infeksi saluran kemih": "Urinary Tract Infection",
    "penyakit alzheimer": "Alzheimer's Disease",
    "demensia": "Dementia",
    "hilang ingatan": "Memory Loss",
    "kehilangan ingatan": "Memory Loss",
    "stroke iskemik": "Ischemic Stroke",
    "stroke hemoragik": "Hemorrhagic Stroke",
    "asam urat": "Gout",
    "kolesterol tinggi": "Hypercholesterolemia",
    "anemia defisiensi besi": "Iron Deficiency Anemia",
    "sirosis hati": "Liver Cirrhosis",
    "radang usus buntu": "Appendicitis",
    "tukak lambung": "Peptic Ulcer",
    "asam lambung": "Gastroesophageal Reflux Disease",
    "preeklampsia": "Preeclampsia",
    "kejang demam": "Febrile Seizure",
    "hipertiroidisme": "Hyperthyroidism",
    "hipotiroidisme": "Hypothyroidism",
    "diare akut": "Acute Diarrhea",
}

_WORD_RE = re.compile(r"[a-zA-Z]+")


def detect_language(text: str) -> ResolvedLanguage:
    """Heuristically classify clinical text as Bahasa Indonesia ('id') or English ('en')."""
    if not text or not text.strip():
        return "en"
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if not tokens:
        return "en"

    id_hits = sum(1 for t in tokens if t in _ID_MARKERS)
    lowered = text.lower()
    phrase_hit = any(p in lowered for p in INDONESIAN_CLINICAL_PHRASES)

    # Strong signal if >=2 Indonesian markers or >=15% token density or matched Indonesian clinical phrase + marker
    if id_hits >= 2 or (id_hits >= 1 and (phrase_hit or (id_hits / len(tokens)) >= 0.15)):
        return "id"
    return "en"


def resolve_language(language: LanguageMode | None, text: str = "") -> ResolvedLanguage:
    """Resolve explicit ('en'/'id') or automatic ('auto') language mode."""
    if language == "id":
        return "id"
    if language == "en" or language is None:
        return "en"
    return detect_language(text)


def lookup_indonesian_english_bridge(term: str) -> str | None:
    """Deterministically map a single Indonesian clinical term/acronym to its canonical English UMLS term."""
    norm = " ".join(term.strip().lower().split())
    if not norm:
        return None
    if norm in INDONESIAN_CLINICAL_ABBREVIATIONS:
        return INDONESIAN_CLINICAL_ABBREVIATIONS[norm][1]
    if norm in INDONESIAN_CLINICAL_PHRASES:
        return INDONESIAN_CLINICAL_PHRASES[norm]
    return None


def expand_indonesian_terms(text: str) -> list[str]:
    """
    Extract canonical English UMLS terms for any Indonesian clinical acronyms or phrases
    detected in `text` (0 LLM calls). Useful to augment Call-1 keywords deterministically.
    """
    if not text or not text.strip():
        return []
    lowered = text.lower()
    found: list[str] = []

    # 1. Exact word-boundary match for Indonesian clinical abbreviations (case-insensitive)
    for abbr, (_, en_term) in INDONESIAN_CLINICAL_ABBREVIATIONS.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(abbr)}(?![a-z0-9])", lowered):
            if en_term not in found:
                found.append(en_term)

    # 2. Substring match for multi-word Indonesian clinical phrases (longest first)
    for id_phrase in sorted(INDONESIAN_CLINICAL_PHRASES.keys(), key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(id_phrase)}(?![a-z0-9])", lowered):
            en_term = INDONESIAN_CLINICAL_PHRASES[id_phrase]
            if en_term not in found:
                found.append(en_term)

    return found
