"""Unit tests verifying Zero-LLM Clinical Semantic Chunking."""

from medlight_graphrag.chunking import ClinicalSemanticChunker
from medlight_graphrag.embeddings import DeterministicHashEmbedder
from medlight_graphrag.telemetry import TokenTelemetryMiddleware


def test_clinical_chunker_preserves_sections_and_uses_zero_llm_calls() -> None:
    telemetry = TokenTelemetryMiddleware(run_name="test_chunking")
    embedder = DeterministicHashEmbedder(dimension=128, telemetry=telemetry)
    chunker = ClinicalSemanticChunker(embedder=embedder, min_tokens=10, max_tokens=60)

    clinical_note = (
        "Chief Complaint\n"
        "Patient presents with acute substernal chest pain radiating to left arm for 2 hours.\n\n"
        "Labs\n"
        "Troponin I elevated at 5.2 ng/mL. ECG demonstrates inferior ST-segment elevation.\n\n"
        "Contraindications\n"
        "Nitroglycerin is strictly contraindicated because the patient took sildenafil 50 mg 6 hours ago. "
        "Administering nitrates alongside PDE5 inhibitors risks profound refractory hypotension and shock. "
        "Immediate percutaneous coronary intervention and aspirin therapy should be prioritized instead."
    )

    chunks = chunker.chunk_document(clinical_note, source_doc="Case_Test", tier=1)
    assert len(chunks) >= 3
    headers = {c.section_header for c in chunks}
    assert "Chief Complaint" in headers
    assert "Labs" in headers
    assert "Contraindications" in headers

    summary = telemetry.summarize()
    # Critical paper claim: 0 LLM calls & 0 LLM tokens during semantic chunking
    assert summary["totals"]["llm_calls"] == 0
    assert summary["totals"]["total_tokens"] == 0
