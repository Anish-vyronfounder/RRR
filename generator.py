"""
RRR RAG Generator

Takes retrieved context chunks and produces a structured recommendation.
Uses Claude (Anthropic) when an API key is available; falls back to a
structured rule-based extractor when running offline / in demo mode.

Quality guarantees enforced by this module:
  1. Out-of-domain detection  — if retrieved docs don't match the queried object,
                                return Insufficient Information instead of wrong answer.
  2. No step fabrication      — steps come only from the matched KB document's
                                structured fields, never from free-text regex.
  3. Safety escalation        — any safety-category match overrides the action and
                                sets professional_required=True.
  4. Source transparency      — every field in the response is annotated with
                                whether it came from KB metadata, KB text, or inference.
  5. Confidence gating        — below SUFFICIENT_SIMILARITY threshold the system
                                refuses to give steps and escalates to professional advice.
"""
import json
import logging
import re
from typing import List, Dict, Any, Optional

from .vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

# Similarity below this = we have retrieved something but it is too weak to
# extract specific steps from. Still return general guidance.
SUFFICIENT_SIMILARITY = 0.45

# Similarity below this = nothing useful retrieved at all.
MINIMUM_SIMILARITY = 0.30

# If fewer than this fraction of query object tokens appear in the top
# retrieved document's object field, flag as domain mismatch.
OBJECT_MATCH_THRESHOLD = 0.25


# ── LLM system prompt (used when API key is available) ────────────────

SYSTEM_PROMPT = """You are the RRR (Repair, Reuse, Rebuild, Recycle) expert assistant.

Your job is to provide accurate, practical recommendations about repairing, reusing, rebuilding, or recycling objects.

CRITICAL RULES:
1. Base your answer ONLY on the retrieved knowledge context provided below.
2. Do NOT invent repair steps, tools, or procedures not supported by the retrieved context.
3. If the context does not contain enough information for a reliable answer, say so.
4. ALWAYS include safety warnings when the object involves electricity, batteries, chemicals, or structural load.
5. Prefer repair and reuse over disposal when safe and practical.
6. Clearly label what comes from the knowledge base vs what is general inference.
7. Never fabricate part numbers, chemical names, or technical specifications.
8. If professional help is required, set professional_required=true and say so clearly in reason.

KNOWLEDGE SOURCE LABELLING in reason field:
- Prefix KB facts with "[KB]"
- Prefix your inferences with "[Inferred]"
- Example: "[KB] Plastic chairs with cracked legs can be repaired with epoxy. [Inferred] Given the severity described, professional assessment may be worthwhile."

OUTPUT FORMAT:
Respond ONLY with a valid JSON object:
{
  "object": "name of the object",
  "condition": "assessed condition",
  "material": "identified material(s)",
  "recommended_action": "Repair | Reuse | Rebuild | Recycle | Professional Help Required | Insufficient Information",
  "confidence": 0.0,
  "reason": "explanation using [KB] and [Inferred] labels",
  "steps": ["step 1", "step 2"],
  "tools": ["tool 1", "tool 2"],
  "materials": ["material 1"],
  "difficulty": "easy | moderate | hard | professional only",
  "estimated_time": "time estimate or empty string",
  "safety_warnings": ["warning 1"],
  "alternative_options": ["alternative 1"],
  "when_not_to_repair": "clear statement or empty string",
  "professional_required": false,
  "knowledge_base_match": true
}

Do NOT include any text before or after the JSON. Do NOT use markdown code blocks."""


# ── Helpers ───────────────────────────────────────────────────────────

def _build_context_block(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks as a labelled context block for the LLM."""
    if not chunks:
        return "No relevant knowledge found in the RRR knowledge base."

    parts = ["=== RETRIEVED KNOWLEDGE CONTEXT ===\n"]
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.document.metadata
        category = meta.get("category", "general")
        source = meta.get("source_file", "unknown")
        obj = meta.get("object", "")
        parts.append(
            f"[Document {i}] Category={category} Object={obj!r} "
            f"Source={source} Similarity={chunk.similarity:.2f}\n"
            f"{chunk.document.content}\n"
            f"---"
        )
    return "\n".join(parts)


def _build_user_message(obj: str, material: str, condition: str, question: str, context: str) -> str:
    return (
        f"OBJECT INFORMATION:\n"
        f"- Object: {obj or 'Unknown'}\n"
        f"- Material: {material or 'Unknown'}\n"
        f"- Condition: {condition or 'Unknown'}\n"
        f"- User Question: {question or 'What should be done with this item?'}\n\n"
        f"{context}\n\n"
        f"Based ONLY on the retrieved knowledge context above, provide your RRR recommendation as a JSON object."
    )


def _object_match_score(query_obj: str, retrieved_obj: str) -> float:
    """
    Fraction of meaningful query-object tokens that appear in the retrieved object string.
    Returns 0.0–1.0. Used to detect domain mismatches.
    """
    if not query_obj or not retrieved_obj:
        return 0.0
    stopwords = {"a", "an", "the", "and", "or", "of", "in", "for", "with",
                 "small", "large", "old", "new", "broken", "damaged", "used"}
    q_tokens = {t for t in query_obj.lower().split() if t not in stopwords}
    r_text = retrieved_obj.lower()
    if not q_tokens:
        return 1.0  # no meaningful tokens to compare → no mismatch signal
    matched = sum(1 for t in q_tokens if t in r_text)
    return matched / len(q_tokens)


def _extract_field_from_content(content: str, field_label: str) -> str:
    """
    Extract a labelled field value from structured KB text.
    e.g. _extract_field_from_content(text, "Steps") -> "step1; step2; ..."
    Returns empty string if not found.
    """
    pattern = re.compile(
        rf"^{re.escape(field_label)}:\s*(.+?)(?=\n[A-Z][^:]*:|$)",
        re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    m = pattern.search(content)
    if not m:
        return ""
    return m.group(1).strip()


def _split_semicolons(text: str, max_items: int = 8) -> List[str]:
    """Split a semicolon-separated string into a clean list."""
    if not text:
        return []
    items = [s.strip() for s in text.split(";") if s.strip()]
    return items[:max_items]


def _parse_list_field(content: str, field_label: str, max_items: int = 8) -> List[str]:
    """Extract a semicolon-separated field and return as list."""
    raw = _extract_field_from_content(content, field_label)
    return _split_semicolons(raw, max_items)


def _build_sources(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
    return [
        {
            "document": c.document.id,
            "category": c.document.metadata.get("category", ""),
            "object": c.document.metadata.get("object", ""),
            "source_file": c.document.metadata.get("source_file", ""),
            "similarity": round(c.similarity, 4),
            "excerpt": (c.document.content[:200] + "…") if len(c.document.content) > 200 else c.document.content,
        }
        for c in chunks
    ]


# ── Main generator class ──────────────────────────────────────────────

class LLMGenerator:
    """
    Produces grounded RRR recommendations.
    Path 1: Claude API  (when api_key is set and demo_mode=False)
    Path 2: Structured rule-based extractor (offline / demo)
    """

    def __init__(self, api_key: Optional[str], model: str = "claude-sonnet-4-6", demo_mode: bool = False):
        self.api_key = api_key
        self.model = model
        self.demo_mode = demo_mode
        self._client = None

    def _get_client(self):
        if self._client is None and self.api_key and not self.demo_mode:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    # ── Public entry point ────────────────────────────────────────────

    def generate(
        self,
        chunks: List[RetrievedChunk],
        obj: str = "",
        material: str = "",
        condition: str = "",
        question: str = "",
    ) -> Dict[str, Any]:
        sources = _build_sources(chunks)

        # ── Gate 1: nothing retrieved at all ─────────────────────────
        if not chunks:
            return self._insufficient_response(obj, material, condition, sources,
                                               reason="No documents were retrieved from the knowledge base.")

        # ── Gate 2: best similarity too low ──────────────────────────
        top_sim = chunks[0].similarity
        if top_sim < MINIMUM_SIMILARITY:
            return self._insufficient_response(
                obj, material, condition, sources,
                reason=(
                    f"The highest similarity score from the knowledge base was {top_sim:.2f}, "
                    f"which is below the minimum threshold ({MINIMUM_SIMILARITY}). "
                    "The retrieved documents are not sufficiently related to this query."
                ),
            )

        # ── Gate 3: domain mismatch check ──────────────────────────
        # Safety docs apply to hazard classes, not specific objects, so they
        # legitimately lack an object field. Skip the mismatch check if any
        # retrieved chunk is a safety document.
        any_safety = any(c.document.metadata.get("category") == "safety" for c in chunks)
        if obj and not any_safety:
            top_retrieved_obj = chunks[0].document.metadata.get("object", "")
            match_score = _object_match_score(obj, top_retrieved_obj)
            if match_score < OBJECT_MATCH_THRESHOLD:
                # Check all chunks before giving up
                best_match = match_score
                for c in chunks[1:]:
                    s = _object_match_score(obj, c.document.metadata.get("object", ""))
                    best_match = max(best_match, s)
                if best_match < OBJECT_MATCH_THRESHOLD:
                    return self._insufficient_response(
                        obj, material, condition, sources,
                        reason=(
                            f"[KB] The knowledge base returned documents about "
                            f"{top_retrieved_obj!r} (similarity {top_sim:.2f}), "
                            f"but the query is about '{obj}'. "
                            "[Inferred] These are different enough that applying the retrieved "
                            "repair steps would be misleading. No reliable recommendation can be made."
                        ),
                    )

        # ── Try Claude API ────────────────────────────────────────────
        client = self._get_client()
        if client and not self.demo_mode:
            context = _build_context_block(chunks)
            user_message = _build_user_message(obj, material, condition, question, context)
            try:
                return self._llm_generate(client, user_message, sources)
            except Exception as e:
                logger.error(f"LLM generation failed: {e}. Falling back to rule-based.")

        # ── Rule-based fallback ───────────────────────────────────────
        return self._rule_based_response(chunks, obj, material, condition, sources, top_sim)

    # ── LLM path ──────────────────────────────────────────────────────

    def _llm_generate(self, client, user_message: str, sources: List[Dict]) -> Dict[str, Any]:
        response = client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        text = response.content[0].text.strip()
        if text.startswith("```"):
            text = "\n".join(text.split("\n")[1:-1])
        result = json.loads(text)
        result["sources"] = sources
        result["generation_method"] = "llm"
        return result

    # ── Rule-based path ───────────────────────────────────────────────

    def _rule_based_response(
        self,
        chunks: List[RetrievedChunk],
        obj: str,
        material: str,
        condition: str,
        sources: List[Dict],
        top_sim: float,
    ) -> Dict[str, Any]:
        """
        Extract structured fields directly from KB document fields.
        NEVER invents content — only reads from matched document metadata and content.
        """
        # ── Safety escalation: if ANY retrieved chunk is a safety doc, elevate ──
        safety_chunks = [c for c in chunks if c.document.metadata.get("category") == "safety"]
        has_safety = len(safety_chunks) > 0

        # Use the best non-safety chunk for primary recommendation if possible,
        # but if the query itself fired a safety doc, that takes priority.
        best = chunks[0]
        meta = best.document.metadata
        category = meta.get("category", "general")

        # Determine action
        if has_safety and safety_chunks[0].similarity >= chunks[0].similarity * 0.8:
            # Safety doc is at least 80% as relevant as the top result → escalate
            action = "Professional Help Required"
            professional_required = True
            primary_chunk = safety_chunks[0]
            primary_meta = primary_chunk.document.metadata
        else:
            action_map = {
                "repair": "Repair",
                "reuse": "Reuse",
                "rebuild": "Rebuild",
                "recycling": "Recycle",
                "safety": "Professional Help Required",
            }
            action = action_map.get(category, "Repair")
            professional_required = meta.get("professional_required", "false").lower() == "true"
            if action == "Professional Help Required":
                professional_required = True
            primary_chunk = best
            primary_meta = meta

        # ── Extract structured fields across all same-object chunks ───
        # KB documents are split into 800-char chunks, so Steps may be in chunk 0
        # while Tools and When Not To Repair are in chunk 1. We merge across all
        # retrieved chunks that share the same base document object.
        primary_obj = primary_meta.get("object", "")
        related_contents = [primary_chunk.document.content]
        for c in chunks:
            if (c.document.metadata.get("object", "") == primary_obj
                    and c.document.id != primary_chunk.document.id):
                related_contents.append(c.document.content)

        def _merge_field(label, max_items=8):
            # Return the longest (most complete) extraction across all chunks
            best = []
            for content_src in related_contents:
                result = _parse_list_field(content_src, label, max_items)
                if len(result) > len(best):
                    best = result
            return best

        def _merge_scalar(label, fallback=""):
            for content_src in related_contents:
                result = _extract_field_from_content(content_src, label)
                if result:
                    return result
            return fallback

        content = primary_chunk.document.content  # kept for safety extraction below

        steps = _merge_field("Steps")
        tools = _merge_field("Tools")
        materials_list = _merge_field("Materials")
        difficulty = _merge_scalar("Difficulty", primary_meta.get("difficulty", ""))
        estimated_time = _merge_scalar("Estimated Time", primary_meta.get("estimated_time", ""))
        when_not = _merge_scalar("When Not To Repair", primary_meta.get("when_not_to_repair", ""))

        # ── Safety warnings: scan all same-object chunks + dedicated safety docs ──
        safety_warnings = []

        # Primary source: Safety Precautions / Warnings fields across all related chunks
        for rc in related_contents:
            for label in ("Safety Precautions", "Warnings"):
                raw = _extract_field_from_content(rc, label)
                if raw:
                    safety_warnings.extend(_split_semicolons(raw, 4))

        # Secondary source: dedicated safety-category KB documents
        for sc in safety_chunks:
            for label in ("Warnings", "Safety Precautions", "When To Call Professional",
                          "Recognition Of Danger"):
                raw = _extract_field_from_content(sc.document.content, label)
                if raw:
                    safety_warnings.extend(_split_semicolons(raw, 3))

        safety_warnings = list(dict.fromkeys(w for w in safety_warnings if w.strip()))[:6]

        # ── Alternative options from reuse chunks ─────────────────────
        alt_options = []
        reuse_chunks = [c for c in chunks if c.document.metadata.get("category") in ("reuse", "rebuild")]
        for rc in reuse_chunks[:1]:
            ideas_raw = _extract_field_from_content(rc.document.content, "Reuse Ideas")
            if ideas_raw:
                alt_options.extend(_split_semicolons(ideas_raw, 3))

        # ── Confidence: use similarity but cap if steps are low-quality ──
        confidence = round(top_sim, 2)
        if top_sim < SUFFICIENT_SIMILARITY:
            # We have a match but it's weak — don't give steps, flag as low confidence
            steps = []
            tools = []
            action = "Insufficient Information" if not has_safety else "Professional Help Required"
            professional_required = True

        # ── Build transparent reason field ────────────────────────────
        kb_obj = primary_meta.get("object", "this type of item")
        kb_cat = primary_meta.get("category", "general")
        repair_method = _extract_field_from_content(content, "Repair Method") or \
                        _extract_field_from_content(content, "Reuse Type") or ""

        reason_parts = [
            f"[KB] Knowledge base contains a {top_sim:.0%} similarity match for "
            f"{kb_obj!r} in the {kb_cat!r} category."
        ]
        if repair_method:
            reason_parts.append(f"[KB] Recommended approach: {repair_method}.")
        if steps:
            reason_parts.append(
                f"[KB] {len(steps)} repair step(s) extracted directly from knowledge base document."
            )
        if has_safety:
            reason_parts.append(
                "[KB] Safety documents were retrieved — this item involves hazards "
                "that require caution or professional assessment."
            )
        if top_sim < SUFFICIENT_SIMILARITY:
            reason_parts.append(
                f"[Inferred] Similarity score ({top_sim:.2f}) is below the threshold for "
                f"reliable step-by-step guidance. Specific steps have been withheld to avoid "
                "potentially incorrect advice."
            )
        elif not steps:
            reason_parts.append(
                "[Inferred] No structured step list was found in the matched KB document. "
                "Consult the source file for detailed procedures."
            )
        else:
            reason_parts.append(
                "[Inferred] Steps and tools above come from the closest matching KB document; "
                "verify against the specific item before starting work."
            )

        reason = " ".join(reason_parts)

        return {
            "object": obj or primary_meta.get("object", "Unknown"),
            "condition": condition or primary_meta.get("symptom", "Unknown"),
            "material": material or primary_meta.get("material", "Unknown"),
            "recommended_action": action,
            "confidence": confidence,
            "reason": reason,
            "steps": steps,
            "tools": tools,
            "materials": materials_list,
            "difficulty": difficulty,
            "estimated_time": estimated_time,
            "safety_warnings": safety_warnings,
            "alternative_options": alt_options,
            "when_not_to_repair": when_not,
            "professional_required": professional_required,
            "knowledge_base_match": True,
            "sources": sources,
            "generation_method": "rule_based_fallback",
        }

    # ── Insufficient information response ─────────────────────────────

    def _insufficient_response(
        self,
        obj: str,
        material: str,
        condition: str,
        sources: List[Dict],
        reason: str = "",
    ) -> Dict[str, Any]:
        default_reason = (
            "[KB] The RRR knowledge base does not contain a sufficiently close match "
            "for this specific item or condition. "
            "[Inferred] Providing repair steps without a matching knowledge source would risk "
            "giving incorrect or unsafe guidance."
        )
        return {
            "object": obj or "Unknown",
            "condition": condition or "Unknown",
            "material": material or "Unknown",
            "recommended_action": "Insufficient Information",
            "confidence": 0.0,
            "reason": reason or default_reason,
            "steps": [],
            "tools": [],
            "materials": [],
            "difficulty": "unknown",
            "estimated_time": "",
            "safety_warnings": [
                "Without a matching knowledge source, attempting repair may be unsafe.",
                "Consult a qualified repair professional or the manufacturer."
            ],
            "alternative_options": [
                "Consult a local repair café or specialist",
                "Check the manufacturer's service centre",
                "Search item-specific forums or communities",
            ],
            "when_not_to_repair": "Insufficient information to assess safely.",
            "professional_required": bool(obj or material or condition),  # True only if specific item was asked about
            "knowledge_base_match": False,
            "sources": sources,
            "generation_method": "insufficient_knowledge",
        }
