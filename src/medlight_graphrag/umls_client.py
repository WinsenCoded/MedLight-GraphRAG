"""Live UMLS UTS REST API Client with Persistent Local SQLite Cache (Tier-3 Grounding)."""

from __future__ import annotations

import html
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from medlight_graphrag.schemas import UMLSConcept
from medlight_graphrag.telemetry import TokenTelemetryMiddleware

load_dotenv()


class UMLSClient:
    """
    Connects to NLM UMLS UTS REST API using UMLS_API_KEY from .env,
    caching every search, concept definition, semantic type (TUI), and clinical relation
    into a persistent SQLite database for zero-latency repeated lookups on HPC.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://uts-ws.nlm.nih.gov/rest",
        cache_db_path: str | Path = "data/cache/umls_cache.sqlite",
        timeout: float = 20.0,
        offline_mode: bool = False,
        telemetry: TokenTelemetryMiddleware | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("UMLS_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.cache_db_path = Path(cache_db_path)
        self.cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.offline_mode = offline_mode
        self.telemetry = telemetry or TokenTelemetryMiddleware()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS term_cache (
                    norm_term TEXT PRIMARY KEY,
                    cui TEXT,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cui_cache (
                    cui TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _normalize_term(term: str) -> str:
        return " ".join(term.strip().lower().split())

    def seed_local_concept(self, concept: UMLSConcept) -> None:
        """Pre-populate SQLite cache (useful for offline unit tests or bulk MRCONSO import)."""
        payload = concept.model_dump_json()
        now = time.time()
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cui_cache (cui, payload_json, updated_at) VALUES (?, ?, ?)",
                (concept.cui, payload, now),
            )
            for term in [concept.preferred_name, *concept.synonyms]:
                norm = self._normalize_term(term)
                if norm:
                    conn.execute(
                        "INSERT OR REPLACE INTO term_cache (norm_term, cui, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                        (norm, concept.cui, payload, now),
                    )
            conn.commit()

    def _get_cached_by_term(self, norm_term: str) -> UMLSConcept | None:
        with sqlite3.connect(self.cache_db_path) as conn:
            row = conn.execute("SELECT payload_json FROM term_cache WHERE norm_term = ?", (norm_term,)).fetchone()
            if row and row[0]:
                data = json.loads(row[0])
                if data.get("cui"):
                    return UMLSConcept(**data)
        return None

    def _get_cached_by_cui(self, cui: str) -> UMLSConcept | None:
        with sqlite3.connect(self.cache_db_path) as conn:
            row = conn.execute("SELECT payload_json FROM cui_cache WHERE cui = ?", (cui,)).fetchone()
            if row and row[0]:
                return UMLSConcept(**json.loads(row[0]))
        return None

    def lookup_term(self, term: str, fetch_relations: bool = True) -> UMLSConcept | None:
        """Resolve a clinical entity string to a grounded Tier-3 UMLSConcept."""
        norm = self._normalize_term(term)
        if not norm:
            return None

        t0 = time.perf_counter()
        cached = self._get_cached_by_term(norm)
        if cached is not None:
            self.telemetry.record_umls_lookup(cache_hit=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
            return cached

        if self.offline_mode or not self.api_key:
            return None

        try:
            with httpx.Client(timeout=self.timeout) as client:
                # 1. Search CUI via UTS /search/current
                search_resp = client.get(
                    f"{self.base_url}/search/current",
                    params={
                        "string": term,
                        "apiKey": self.api_key,
                        "returnIdType": "concept",
                        "pageSize": 3,
                    },
                )
                search_resp.raise_for_status()
                results = search_resp.json().get("result", {}).get("results", [])
                if not results or results[0].get("ui") == "NONE":
                    self._cache_negative_term(norm)
                    self.telemetry.record_umls_lookup(cache_hit=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    return None

                cui = str(results[0]["ui"])
                pref_name = str(results[0].get("name", term))

                # Check if CUI already fetched
                existing_cui = self._get_cached_by_cui(cui)
                if existing_cui is not None:
                    self._link_term_to_concept(norm, existing_cui)
                    self.telemetry.record_umls_lookup(cache_hit=True, latency_ms=(time.perf_counter() - t0) * 1000.0)
                    return existing_cui

                # 2. Fetch concept details (Semantic Types)
                semantic_types: list[str] = []
                cui_resp = client.get(
                    f"{self.base_url}/content/current/CUI/{cui}",
                    params={"apiKey": self.api_key},
                )
                if cui_resp.status_code == 200:
                    cui_data = cui_resp.json().get("result", {})
                    pref_name = str(cui_data.get("name", pref_name))
                    semantic_types = [st.get("name", "") for st in cui_data.get("semanticTypes", []) if st.get("name")]

                # 3. Fetch authoritative UMLS definitions
                definition = ""
                def_resp = client.get(
                    f"{self.base_url}/content/current/CUI/{cui}/definitions",
                    params={"apiKey": self.api_key, "pageSize": 3},
                )
                if def_resp.status_code == 200:
                    defs = def_resp.json().get("result", [])
                    if isinstance(defs, list) and defs:
                        # Prefer concise technical ontologies (NCI, MSH, SNOMEDCT_US) over verbose HTML pages
                        preferred_sources = ("NCI", "MSH", "SNOMEDCT_US", "CSP", "MEDLINEPLUS")
                        chosen = next((d for d in defs if d.get("rootSource") in preferred_sources), defs[0])
                        raw_def = html.unescape(str(chosen.get("value", "")))
                        definition = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw_def)).strip()

                # 4. Fetch high-value UMLS clinical relations (e.g. may_treat, contraindicated_with, isa)
                relations: list[dict[str, str]] = []
                if fetch_relations:
                    rel_resp = client.get(
                        f"{self.base_url}/content/current/CUI/{cui}/relations",
                        params={"apiKey": self.api_key, "pageSize": 10},
                    )
                    if rel_resp.status_code == 200:
                        raw_rels = rel_resp.json().get("result", [])
                        if isinstance(raw_rels, list):
                            for r in raw_rels[:8]:
                                rel_label = str(r.get("additionalRelationLabel") or r.get("relationLabel") or "")
                                target_name = str(r.get("relatedIdName") or "")
                                if rel_label and target_name:
                                    relations.append({"relation": rel_label, "target": target_name})

                concept = UMLSConcept(
                    cui=cui,
                    preferred_name=pref_name,
                    semantic_types=semantic_types,
                    definition=definition,
                    synonyms=[term] if norm != self._normalize_term(pref_name) else [],
                    relations=relations,
                )
                self.seed_local_concept(concept)
                self._link_term_to_concept(norm, concept)
                self.telemetry.record_umls_lookup(cache_hit=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
                return concept
        except Exception:
            self.telemetry.record_umls_lookup(cache_hit=False, latency_ms=(time.perf_counter() - t0) * 1000.0)
            return None

    def register_term_alias(self, term: str, concept: UMLSConcept) -> None:
        """Persistently link a localized alias (e.g., Indonesian clinical term) to an existing UMLSConcept."""
        norm = self._normalize_term(term)
        if norm:
            self._link_term_to_concept(norm, concept)

    def _link_term_to_concept(self, norm_term: str, concept: UMLSConcept) -> None:
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO term_cache (norm_term, cui, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                (norm_term, concept.cui, concept.model_dump_json(), time.time()),
            )
            conn.commit()

    def _cache_negative_term(self, norm_term: str) -> None:
        with sqlite3.connect(self.cache_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO term_cache (norm_term, cui, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                (norm_term, None, json.dumps({"cui": None}), time.time()),
            )
            conn.commit()
