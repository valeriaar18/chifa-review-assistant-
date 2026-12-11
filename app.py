import json
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="CHIFA Review Workspace",
    page_icon="📚",
    layout="wide",
)

st.title("📚 CHIFA — Review & Systematic Review Workspace")
st.caption("أداة شخصية لمقالات Review و Systematic Review فقط — بدون اختلاق مراجع أو نتائج")

if "protocol" not in st.session_state:
    st.session_state.protocol = None
if "references" not in st.session_state:
    st.session_state.references = []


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
        papers.append({
            "selected": True,
            "title": item.get("title") or "بدون عنوان",
            "authors": ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else ""),
            "year": item.get("publication_year") or "",
            "venue": venue,
            "doi": doi_clean,
            "url": landing_url,
            "abstract": abstract_text if abstract_text else "Abstract غير متوفر في الفهرس المفتوح (لا يتم اختلاقه)",
            "status": "Included",
        })
    return papers


with st.sidebar:
    st.header("الإعدادات")
    api_key = st.text_input("مفتاح Gemini API", type="password", help="من Google AI Studio")
    review_type = st.selectbox("نوع المقال", ["Systematic Review", "Narrative / Critical Review"])
    output_lang = st.selectbox("لغة المخرجات", ["English", "Français", "العربية"])
    st.divider()
    st.markdown(f"**المراجع المحفوظة:** {len(st.session_state.references)}")
    included_count = sum(1 for r in st.session_state.references if r.get("status") == "Included")
    st.markdown(f"**المقبولة للفرز:** {included_count}")

tab1, tab2 = st.tabs(["1️⃣ ضبط إطار المراجعة", "2️⃣ جمع وفرز المراجع"])

with tab1:
    st.subheader("الوحدة 1: ضبط إطار المراجعة")
    topic_input = st.text_area(
        "الموضوع أو السؤال البحثي الأولي",
        placeholder="مثال: Reliability of AI in predicting and designing gene expression regulation technologies",
        height=100,
    )
    inclusion_criteria = st.text_area("معايير القبول (Inclusion Criteria)", height=70)
    exclusion_criteria = st.text_area("معايير الاستبعاد (Exclusion Criteria)", height=70)

    if st.button("تحليل الموضوع وضبط الإطار", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        elif not topic_input.strip():
            st.warning("اكتبي الموضوع أو السؤال البحثي.")
        else:
            with st.spinner("جاري تحليل الموضوع وبناء الإطار..."):
                client = genai.Client(api_key=api_key.strip())
                prompt = f"""
You are a rigorous academic research methodologist specializing ONLY in Review Articles and Systematic Reviews.
Do NOT invent citations, DOIs, datasets, or experimental results.
Write scientific fields/titles/questions in {output_lang}, and provide clear Arabic explanations where helpful.

Input Topic / Question:
{topic_input}
Review Type: {review_type}
Inclusion Criteria: {inclusion_criteria or "Not specified"}
Exclusion Criteria: {exclusion_criteria or "Not specified"}

Return a valid JSON object with keys:
- "scientific_domain": string
- "topic_analysis": string
- "research_axes": list of strings
- "keywords": list of strings
- "research_questions": list of strings
- "alternative_titles": list of strings
- "protocol_summary": string
"""
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json"),
                )
                try:
                    st.session_state.protocol = json.loads(resp.text)
                    st.success("تم إعداد إطار المراجعة بنجاح!")
                except json.JSONDecodeError:
                    st.error("تعذر قراءة التنسيق، أعيدي المحاولة.")

    if st.session_state.protocol:
        p = st.session_state.protocol
        st.divider()
        st.markdown("### المجال العلمي")
        st.write(p.get("scientific_domain", ""))
        st.markdown("### تحليل الموضوع")
        st.write(p.get("topic_analysis", ""))
        st.markdown("### محاور البحث")
        for ax in p.get("research_axes", []):
            st.markdown(f"- {ax}")
        st.markdown("### الكلمات المفتاحية")
        st.code(", ".join(p.get("keywords", [])), language="text")
        st.markdown("### الأسئلة البحثية")
        for i, rq in enumerate(p.get("research_questions", []), 1):
            st.markdown(f"**RQ{i}:** {rq}")
        st.markdown("### عناوين علمية بديلة")
        for t in p.get("alternative_titles", []):
            st.markdown(f"- {t}")
        st.info(p.get("protocol_summary", ""))

with tab2:
    st.subheader("الوحدة 2: جمع وفرز المراجع (OpenAlex)")
    st.caption("يستخرج البيانات الوصفية الحقيقية وAbstract دون ادعاء الوصول لنص كامل غير متاح.")

    default_q = ""
    if st.session_state.protocol and st.session_state.protocol.get("keywords"):
        default_q = " ".join(st.session_state.protocol["keywords"][:4])

    search_query = st.text_input("عبارة البحث العلمي", value=default_q, placeholder="مثال: gene expression regulation deep learning review")
    max_res = st.slider("عدد النتائج المطلوبة", min_value=5, max_value=25, value=10)

    if st.button("بحث عن المراجع", type="primary"):
        if not search_query.strip():
            st.warning("أدخلي عبارة بحث أولاً.")
        else:
            with st.spinner("جاري البحث في OpenAlex..."):
                try:
                    found = search_openalex(search_query.strip(), max_res)
                    existing_titles = {r["title"].lower() for r in st.session_state.references}
                    added = 0
                    for item in found:
                        if item["title"].lower() not in existing_titles:
                            st.session_state.references.append(item)
                            existing_titles.add(item["title"].lower())
                            added += 1
                    st.success(f"تم جلب {len(found)} نتيجة وإضافة {added} مرجع جديد.")
                except Exception as e:
                    st.error(f"حدث خطأ أثناء البحث: {e}")

    if st.session_state.references:
        st.divider()
        st.markdown("### قائمة المراجع والفرز")
        for idx, ref in enumerate(st.session_state.references):
            with st.expander(f"{idx+1}. {ref['title']} ({ref['year']}) — [{ref['status']}]"):
                st.markdown(f"**الباحثون:** {ref['authors'] or 'غير متوفر'}")
                st.markdown(f"**المجلة / المؤتمر:** {ref['venue']}")
                st.markdown(f"**DOI:** {ref['doi']}")
                if ref["url"]:
                    st.markdown(f"**الرابط:** {ref['url']}")
                st.markdown(f"**Abstract:** {ref['abstract']}")
                new_status = st.selectbox(
                    "حالة الفرز",
                    ["Included", "Excluded", "Pending"],
                    index=["Included", "Excluded", "Pending"].index(ref.get("status", "Included")),
                    key=f"status_{idx}",
                )
                st.session_state.references[idx]["status"] = new_status

        df_refs = pd.DataFrame(st.session_state.references)
        st.download_button(
            "تحميل جدول المراجع (CSV)",
            data=df_refs.to_csv(index=False).encode("utf-8-sig"),
            file_name="references_screening.csv",
            mime="text/csv",
        )
