"""Reproducible configuration of a retrieval run.

The values preselected on DEV are in ``docs/v2_retrieval/retrieval_config.json``. The embedding
dimension, the candidate budget and the number of sections are fixed by the phase and by the
frozen benchmark: they are validated, not tunable.
"""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from financial_ai_copilot.ingestion.catalog import ROOT
from financial_ai_copilot.retrieval import NORMALIZER_VERSION, SERIALIZER_VERSION

DEFAULT_CONFIG = ROOT / "docs" / "v2_retrieval" / "retrieval_config.json"
DIMENSION = 1536
MAX_CANDIDATES = 50
SECTIONS = 5

Positive = Annotated[int, Field(gt=0)]
Weight = Annotated[float, Field(ge=0, le=1)]


class ConfigError(RuntimeError):
    """The retrieval configuration cannot be accepted."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkingConfig(_Strict):
    target_chars: Positive = 900
    max_chars: Positive = 1600
    overlap_chars: Annotated[int, Field(ge=0)] = 150
    # A table is split only above this size, far over any table of the corpus.
    table_max_chars: Positive = 6000

    @model_validator(mode="after")
    def _ordered(self) -> "ChunkingConfig":
        if not self.overlap_chars < self.target_chars <= self.max_chars:
            raise ValueError("overlap_chars < target_chars <= max_chars is required")
        return self

    @property
    def index_id(self) -> str:
        """Identity of an index: chunking, serialisation and normalisation."""
        value = {
            **self.model_dump(),
            "serializer_version": SERIALIZER_VERSION,
            "normalizer_version": NORMALIZER_VERSION,
        }
        return _digest(value)[:12]


class LexicalConfig(_Strict):
    query_mode: Literal["any_term", "websearch"] = "any_term"
    rank_function: Literal["ts_rank", "ts_rank_cd"] = "ts_rank"
    rank_normalization: Annotated[int, Field(ge=0, le=63)] = 0
    heading_weight: Weight = 1.0
    body_weight: Weight = 0.4
    exact_weight: Weight = 0.1


class EmbeddingConfig(_Strict):
    index_model: Literal["embed-v5.0-pro"] = "embed-v5.0-pro"
    query_model: Literal["embed-v5.0-fast"] = "embed-v5.0-fast"
    dimension: Literal[1536] = DIMENSION
    batch_size: Annotated[int, Field(gt=0, le=96)] = 96  # API limit of texts per call


class RrfConfig(_Strict):
    k: Positive = 60


class RerankConfig(_Strict):
    model: Literal["rerank-v5.0-pro"] = "rerank-v5.0-pro"
    max_candidates: Annotated[int, Field(gt=0, le=MAX_CANDIDATES)] = MAX_CANDIDATES
    max_tokens_per_doc: Positive = 4096


class RetrievalConfig(_Strict):
    config_version: str = "1"
    chunking: ChunkingConfig = ChunkingConfig()
    lexical: LexicalConfig = LexicalConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    rrf: RrfConfig = RrfConfig()
    rerank: RerankConfig = RerankConfig()
    max_candidates: Literal[50] = MAX_CANDIDATES  # same budget for every strategy
    sections: Literal[5] = SECTIONS

    @property
    def sha256(self) -> str:
        return _digest(self.model_dump())


def _digest(value: dict) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path = DEFAULT_CONFIG) -> RetrievalConfig:
    try:
        return RetrievalConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        raise ConfigError(f"invalid retrieval configuration {path.name}: {exc}") from exc
