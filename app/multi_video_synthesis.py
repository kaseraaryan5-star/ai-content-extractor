"""Multi-Video Cross-Source Synthesis & Structured Study-Guide Engine (v3.0.0)."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List

STOPWORDS = {
    "the", "and", "is", "in", "to", "of", "a", "for", "that", "on", "with", "as",
    "are", "this", "by", "be", "at", "or", "from", "an", "was", "it", "we", "can",
    "you", "your", "have", "has", "not", "but", "what", "which", "when", "how",
}


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9_]{3,}", (text or "").lower())
    return [w for w in words if w not in STOPWORDS]


def compare_video_transcripts(videos: List[Dict[str, Any]], top_k: int = 5) -> Dict[str, Any]:
    """Compare multiple video transcripts to surface consensus topics and unique per-video insights."""
    if not videos:
        return {"video_count": 0, "consensus_topics": [], "unique_insights": []}

    per_video_tokens: List[tuple[str, str, set[str], List[Dict[str, str]]]] = []
    doc_freq: Counter[str] = Counter()

    for vid in videos:
        vid_id = vid.get("video_id", "unknown")
        title = vid.get("title", vid_id)
        segments = vid.get("segments", [])
        tokens: set[str] = set()
        for seg in segments:
            tokens.update(_tokenize(seg.get("text", "")))
        for tok in tokens:
            doc_freq[tok] += 1
        per_video_tokens.append((vid_id, title, tokens, segments))

    consensus_terms = [
        {"term": term, "video_coverage": count, "coverage_pct": round((count / len(videos)) * 100, 1)}
        for term, count in doc_freq.most_common()
        if count >= min(2, len(videos))
    ][:top_k]

    unique_insights: List[Dict[str, Any]] = []
    for vid_id, title, tokens, segments in per_video_tokens:
        unique_terms = sorted([t for t in tokens if doc_freq[t] == 1])[:top_k]
        highlight = segments[0] if segments else {"timestamp": "00:00", "text": ""}
        unique_insights.append(
            {
                "video_id": vid_id,
                "title": title,
                "unique_terms": unique_terms,
                "lead_citation": f"[{vid_id} @ {highlight.get('timestamp', '00:00')}] {highlight.get('text', '')[:140]}",
            }
        )

    return {
        "video_count": len(videos),
        "consensus_topics": consensus_terms,
        "unique_insights": unique_insights,
    }


def build_structured_study_guide(title: str, segments: List[Dict[str, str]], max_items: int = 5) -> Dict[str, Any]:
    """Build a deterministic timestamped study guide and revision checklist from transcript segments."""
    all_tokens: Counter[str] = Counter()
    takeaways: List[Dict[str, str]] = []

    for seg in segments:
        ts = seg.get("timestamp", "00:00")
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        all_tokens.update(_tokenize(txt))
        if len(takeaways) < max_items:
            takeaways.append({"timestamp": ts, "point": txt})

    key_concepts = [term for term, _ in all_tokens.most_common(max_items)]
    checklist = [f"Verify concept '{c}' at cited timestamp" for c in key_concepts[:3]]

    return {
        "title": title,
        "segment_count": len(segments),
        "key_concepts": key_concepts,
        "timestamped_takeaways": takeaways,
        "revision_checklist": checklist,
    }
