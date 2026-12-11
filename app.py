import io
import json
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

st.set_page_config(
    page_title="CHIFA Research AI — Review Studio",
    page_icon="📚",
    layout="wide",
)

st.title("📚 CHIFA Research AI — Review & Systematic Review Platform")
st.caption(
    "منصة شخصية لمقالات Review و Systematic Review ومراجعة الأوراق البحثية — التزام صارم بعدم اختلاق أي مراجع أو DOIs أو نتائج"
)

# --- تهيئة حالة الجلسة ---
if "protocol" not in st.session_state:
    st.session_state.protocol = None
if "references" not in st.session_state:
    st.session_state.references = []
if "pdf_records" not in st.session_state:
    st.session_state.pdf_records = []
if "gaps_report" not in st.session_state:
    st.session_state.gaps_report = ""
if "draft_output" not in st.session_state:
    st.session_state.draft_output = ""
if "supervisor_notes" not in st.session_state:
    st.session_state.supervisor_notes = ""
if "formatting_guide" not in st.session_state:
    st.session_state.formatting_guide = ""
if "paper_review_report" not in st.session_state:
    st.session_state.paper_review_report = ""


def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key.strip())


def call_gemini(
    api_key: str,
    prompt: str,
    model_name: str = "gemini-2.5-flash",
    json_mode: bool = False,
) -> str:
    client = get_gemini_client(api_key)
    cfg = (
        types.GenerateContentConfig(response_mime_type="application/json")
        if json_mode
        else None
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=cfg,
    )
    return resp.text or ""


def reconstruct_openalex_abstract(inv_idx: dict | None) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    words = {}
    for word, positions in inv_idx.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words.keys()))


def search_openalex(query: str, max_results: int = 10) -> list[dict]:
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": max_results,
        "select": "id,title,authorships,publication_year,primary_location,doi,abstract_inverted_index",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    results = resp.json().get("results", [])
    papers = []
    for item in results:
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in item.get("authorships", [])
            if a.get("author", {}).get("display_name")
        ]
        loc = item.get("primary_location") or {}
        source_obj = loc.get("source") or {}
        venue = source_obj.get("display_name") or "غير محدد"
        doi_raw = item.get("doi") or ""
        doi_clean = doi_raw.replace("https://doi.org/", "") if doi_raw else "غير متوفر"
        landing_url = loc.get("landing_page_url") or item.get("id") or ""
        abstract_text = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        papers.append(
            {
                "title": item.get("title") or "بدون عنوان",
                "authors": ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else ""),
                "year": item.get("publication_year") or "",
                "venue": venue,
                "doi": doi_clean,
                "url": landing_url,
                "abstract": abstract_text
                if abstract_text
                else "Abstract غير متوفر في الفهرس المفتوح (لا يتم اختلاقه)",
                "status": "Included",
            }
        )
    return papers


def extract_text_from_pdf(uploaded_file) -> tuple[str, int]:
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages_text = []
    for idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        if txt.strip():
            pages_text.append(f"[Page {idx + 1}]\n{txt}")
    full_text = "\n\n".join(pages_text)
    return full_text, len(reader.pages)


def build_grounding_context(max_chars: int = 18000) -> str:
    parts = []
    if st.session_state.protocol:
        parts.append("=== REVIEW PROTOCOL ===\n" + json.dumps(st.session_state.protocol, ensure_ascii=False, indent=2))
    if st.session_state.references:
        inc = [r for r in st.session_state.references
