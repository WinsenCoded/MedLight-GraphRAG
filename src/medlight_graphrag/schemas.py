"""Pydantic schemas for MedLight-GraphRAG Triple-Tier Knowledge Graph and Retrieval."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ClinicalChunk(BaseModel):
    """A semantically coherent clinical text chunk."""

    chunk_id: str
    source_doc: str
    tier: Literal[1, 2, 3] = 1
    section_header: str = "General"
    text: str
    token_count: int = 0
    clinical_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class UMLSConcept(BaseModel):
    """Standardized Tier-3 UMLS Concept fetched from UTS REST API and cached locally."""

    cui: str
    preferred_name: str
    semantic_types: list[str] = Field(default_factory=list)
    definition: str = ""
    synonyms: list[str] = Field(default_factory=list)
    relations: list[dict[str, str]] = Field(default_factory=list)


class ClinicalEntity(BaseModel):
    """LightRAG Key-Value entity node grounded to MedGraphRAG 3-tier provenance."""

    entity_id: str
    name: str
    entity_type: str
    key: str
    value: str
    clinical_tag: str = "Pathophysiology_and_Etiology"
    tier: Literal[1, 2, 3] = 1
    cui: str | None = None
    source_chunk_ids: list[str] = Field(default_factory=list)
    linked_tier2_ids: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


class ClinicalRelation(BaseModel):
    """LightRAG Key-Value relational edge with high-level thematic retrieval keys."""

    relation_id: str
    source_id: str
    target_id: str
    relation_label: str
    key: str
    value: str
    clinical_tag: str = "Pathophysiology_and_Etiology"
    weight: float = 5.0
    tier: Literal[1, 2, 3] = 1
    source_chunk_ids: list[str] = Field(default_factory=list)


class DualKeywords(BaseModel):
    """Output of Call 1 (Prompt P3): LightRAG dual-level keywords + MedGraphRAG tag router."""

    low_level_keywords: list[str] = Field(default_factory=list)
    high_level_keywords: list[str] = Field(default_factory=list)
    clinical_tags: list[str] = Field(default_factory=list)
    native_keywords: list[str] = Field(default_factory=list)
    english_query: str = ""
    detected_language: str = "en"


class EvidenceItem(BaseModel):
    """A single citable evidence unit packed into the token-budgeted prompt."""

    citation_id: str  # e.g. "T1:chunk_01", "T2:tb_14", "T3:C0027051"
    alias: str = ""  # Short LLM-friendly alias e.g. "E1", "E2" mapped deterministically back to citation_id
    tier: Literal[1, 2, 3]
    level: Literal["low", "high"]
    content: str
    score: float = 0.0
    rerank_confidence: float = 1.0
    token_count: int = 0


class RetrievedContext(BaseModel):
    """Packed dual-level Triple-Tier evidence strictly within B_max tokens."""

    dual_keywords: DualKeywords
    low_level_items: list[EvidenceItem] = Field(default_factory=list)
    high_level_items: list[EvidenceItem] = Field(default_factory=list)
    total_context_tokens: int = 0
    token_budget: int = 3000
    valid_citation_ids: set[str] = Field(default_factory=set)
    alias_map: dict[str, str] = Field(default_factory=dict)

    def format_low_level(self, use_aliases: bool = False) -> str:
        if not self.low_level_items:
            return "(No low-level entity evidence retrieved.)"
        if use_aliases:
            return "\n".join(
                f"- [{it.alias or it.citation_id}] (Tier-{it.tier}) {it.content}"
                for it in self.low_level_items
            )
        return "\n".join(f"- [{it.citation_id}] {it.content}" for it in self.low_level_items)

    def format_high_level(self, use_aliases: bool = False) -> str:
        if not self.high_level_items:
            return "(No high-level relational evidence retrieved.)"
        if use_aliases:
            return "\n".join(
                f"- [{it.alias or it.citation_id}] (Tier-{it.tier}) {it.content}"
                for it in self.high_level_items
            )
        return "\n".join(f"- [{it.citation_id}] {it.content}" for it in self.high_level_items)


class CitationAuditResult(BaseModel):
    """Zero-Hallucination deterministic verification of inline [T1/T2/T3:...] citations."""

    cited_ids: list[str] = Field(default_factory=list)
    valid_cited_ids: list[str] = Field(default_factory=list)
    hallucinated_cited_ids: list[str] = Field(default_factory=list)
    citation_precision: float = 1.0
    tiers_covered: list[int] = Field(default_factory=list)


class QueryResult(BaseModel):
    """Complete result returned by MedLight-GraphRAG or any baseline system."""

    query: str
    answer: str
    extracted_choice: str | None = None
    system_name: str
    retrieved_context: RetrievedContext | None = None
    citation_audit: CitationAuditResult | None = None
    query_prompt_tokens: int = 0
    query_completion_tokens: int = 0
    query_llm_calls: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
