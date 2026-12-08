"""Data shapes for property triage.

`TriageResult` is what the model must return (it is also turned into the JSON schema of the
`submit_triage` tool, so the model is forced into this structure). Everything is validated with
Pydantic before it is stored, so a malformed model answer can never reach the UI as "Ready".
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
MAX_PHOTOS = 5
MAX_PHOTO_BYTES = 5 * 1024 * 1024
MIN_DESCRIPTION_CHARS = 30
MAX_DESCRIPTION_CHARS = 5000
MAX_ADDRESS_CHARS = 200
ALLOWED_IMAGE_FORMATS = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}

# Full UK postcode, e.g. "SW1A 1AA", "M1 1AE". Case-insensitive, optional single space.
UK_POSTCODE_RE = re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}$", re.IGNORECASE)


class SubmissionInput(BaseModel):
    address: str = Field(min_length=3, max_length=MAX_ADDRESS_CHARS)
    postcode: Optional[str] = None
    description: str = Field(min_length=MIN_DESCRIPTION_CHARS, max_length=MAX_DESCRIPTION_CHARS)

    @field_validator("address", "description", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v

    @field_validator("postcode", mode="before")
    @classmethod
    def _postcode(cls, v):
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        v = " ".join(str(v).upper().split())
        if not UK_POSTCODE_RE.match(v):
            raise ValueError("Enter a valid UK postcode, e.g. SW1A 1AA")
        if " " not in v:  # normalise to "OUTWARD INWARD"
            v = f"{v[:-3]} {v[-3:]}"
        return v


# --------------------------------------------------------------------------
# Model output
# --------------------------------------------------------------------------
class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class DefectCategory(str, Enum):
    damp_mould = "damp_mould"
    structural = "structural"
    roof = "roof"
    windows_doors = "windows_doors"
    electrics = "electrics"
    plumbing = "plumbing"
    heating = "heating"
    fire_safety = "fire_safety"
    pests = "pests"
    decoration = "decoration"
    other = "other"


class PropertyType(str, Enum):
    detached = "detached"
    semi_detached = "semi_detached"
    terraced = "terraced"
    flat = "flat"
    bungalow = "bungalow"
    other = "other"
    unknown = "unknown"


class Condition(str, Enum):
    good = "good"
    fair = "fair"
    poor = "poor"
    unknown = "unknown"


class EvidenceSource(str, Enum):
    description = "description"
    photo = "photo"
    knowledge_base = "knowledge_base"
    external = "external"


class PropertyFacts(BaseModel):
    property_type: PropertyType = Field(description="Use 'unknown' if not stated or visible.")
    bedrooms: Optional[int] = Field(default=None, ge=0, le=50, description="null if not stated.")
    bathrooms: Optional[int] = Field(default=None, ge=0, le=50, description="null if not stated.")
    year_built: Optional[str] = Field(default=None, description="As stated, e.g. '1930s'. null if unknown.")
    heating: Optional[str] = Field(default=None, description="e.g. 'gas combi boiler'. null if unknown.")
    epc_rating: Optional[str] = Field(default=None, description="A-G if stated, else null.")
    features: list[str] = Field(default_factory=list, description="Notable features, e.g. 'garden'.")


class CostEstimate(BaseModel):
    low: int = Field(ge=0)
    high: int = Field(ge=0)
    currency: str = "GBP"


class Defect(BaseModel):
    category: DefectCategory
    title: str = Field(max_length=120)
    description: str = Field(max_length=800)
    severity: Severity
    source: EvidenceSource = Field(description="Where the evidence for this defect comes from.")
    evidence: str = Field(max_length=500, description="Quote from the description or what is visible in the photo.")
    photo_indexes: list[int] = Field(default_factory=list, description="1-based numbers of photos that show it.")
    confidence: float = Field(ge=0, le=1)
    estimated_cost: Optional[CostEstimate] = Field(
        default=None, description="Copy exactly from estimate_repair_cost for this category+severity; null if not called.")
    citation_ids: list[str] = Field(default_factory=list, description="source_id values of citations that support this defect.")


class Risk(BaseModel):
    title: str = Field(max_length=120)
    detail: str = Field(max_length=800)
    severity: Severity
    source: EvidenceSource
    citation_ids: list[str] = Field(default_factory=list, description="source_id values of citations that support this risk.")


class MissingInfo(BaseModel):
    item: str = Field(max_length=120, description="What is missing, e.g. 'Gas safety certificate'.")
    why_it_matters: str = Field(max_length=400)


class Citation(BaseModel):
    source_id: str = Field(description="Exact source_id of a search_knowledge_base result, e.g. 'gas-safety#2'.")
    title: str
    excerpt: str = Field(max_length=600, description="Verbatim quote (1-2 sentences) copied from that result's text.")
    supports: str = Field(max_length=300, description="The statement in this triage that the quote supports.")
    publisher: Optional[str] = Field(default=None, description="Leave null; filled in by the server.")
    source_url: Optional[str] = Field(default=None, description="Leave null; filled in by the server.")


class TriageResult(BaseModel):
    summary: str = Field(max_length=1500, description="3-5 sentence plain-English summary for a human reviewer.")
    overall_condition: Condition
    property: PropertyFacts
    defects: list[Defect] = Field(default_factory=list)
    risks: list[Risk] = Field(default_factory=list)
    missing_info: list[MissingInfo] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    recommended_action: str = Field(max_length=500, description="Next step for the reviewer, e.g. 'Book damp survey'.")
    photos_relevant: bool = Field(description="false if any photo does not show a property (interior or exterior).")
    confidence: float = Field(ge=0, le=1, description="Overall confidence in this triage, 0-1.")


def tool_input_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON schema with $refs inlined, for use as a Bedrock tool inputSchema."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].rsplit("/", 1)[-1]])
            # Drop Pydantic's "title" annotations (strings) but keep a *property* named "title" (a dict).
            return {k: resolve(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


# --------------------------------------------------------------------------
# Knowledge-base document metadata (written as metadata.json next to each ingested version)
# --------------------------------------------------------------------------
class DocumentMetadata(BaseModel):
    doc_id: str
    title: str
    source: str = Field(description="Original file name.")
    source_url: str | None = None
    publisher: str | None = None
    category: str
    tags: list[str] = Field(default_factory=list)
    version: int = Field(ge=1)
    status: Literal["processing", "current", "superseded", "archived"]
    content_hash: str | None = Field(default=None, description="sha256 of the extracted Markdown.")
    file_hash: str = Field(description="sha256 of the uploaded file.")
    uploaded_by: str | None = None
    uploaded_at: str
    page_count: int | None = None
    language: str | None = None
    label_source: str | None = Field(default=None, description="ai | rules | file | manual | failed")
    label_confidence: float | None = None
    format: str | None = None
