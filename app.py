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
        parts.append(
            "=== REVIEW PROTOCOL ===\n"
            + json.dumps(st.session_state.protocol, ensure_ascii=False, indent=2)
        )
    if st.session_state.references:
        inc = [r for r in st.session_state.references if r.get("status") == "Included"]
        refs_to_show = inc if inc else st.session_state.references
        ref_lines = []
        for i, r in enumerate(refs_to_show[:25], 1):
            ref_lines.append(
                f"{i}. Title: {r['title']} | Authors: {r['authors']} | Year: {r['year']} | Venue: {r['venue']} | DOI: {r['doi']} | Status: {r['status']}\nAbstract/Excerpt: {r['abstract'][:500]}"
            )
        parts.append("=== SCREENED REFERENCES ===\n" + "\n".join(ref_lines))
    if st.session_state.pdf_records:
        pdf_lines = []
        for rec in st.session_state.pdf_records:
            pdf_lines.append(
                f"PDF: {rec['filename']} (Pages: {rec['pages']})\nExtracted Analysis:\n{rec['analysis']}"
            )
        parts.append("=== ANALYZED PDF EXTRACTS ===\n" + "\n\n".join(pdf_lines))
    combined = "\n\n".join(parts) if parts else "No sources loaded yet."
    return combined[:max_chars]


ANTI_HALLUCINATION_RULE = """
STRICT SCIENTIFIC INTEGRITY RULES:
1. You ONLY support Review Articles, Systematic Reviews, and academic critique of review/research manuscripts.
2. NEVER invent, guess, or fabricate citations, author names, publication years, DOIs, URLs, datasets, or experimental metrics/results.
3. If information is missing from the provided context or PDFs, explicitly state: "غير مذكور في المصادر المتوفرة" / "Not stated in provided sources".
4. Ground every claim strictly in the provided references, PDF extracts, or user text.
"""

# --- الشريط الجانبي ---
with st.sidebar:
    st.header("⚙️ إعدادات الجلسة")
    api_key = st.text_input(
        "مفتاح Gemini API",
        type="password",
        help="أدخلي مفتاحك من Google AI Studio",
    )
    review_type = st.selectbox(
        "نوع العمل البحثي",
        ["Systematic Review", "Narrative / Critical Review", "Scoping Review"],
    )
    writing_lang = st.selectbox("لغة الصياغة العلمية", ["English", "Français"])
    explanation_lang = st.selectbox("لغة الشرح والتوجيه", ["العربية", "English", "Français"])
    st.divider()
    included_refs = [r for r in st.session_state.references if r.get("status") == "Included"]
    st.markdown(f"📌 **الإطار البحثي:** {'جاهز' if st.session_state.protocol else 'لم يُضبط بعد'}")
    st.markdown(f"📚 **المراجع المقبولة:** {len(included_refs)} / {len(st.session_state.references)}")
    st.markdown(f"📄 **ملفات PDF المحللة:** {len(st.session_state.pdf_records)}")

# --- الوحدات الثمانية ---
tabs = st.tabs(
    [
        "1️⃣ الإطار والبروتوكول",
        "2️⃣ البحث والفرز (OpenAlex)",
        "3️⃣ محلل PDF والتوليف",
        "4️⃣ كاشف الفجوات",
        "5️⃣ مساعد الكتابة",
        "6️⃣ المشرف الذكي",
        "7️⃣ التنسيق العلمي",
        "8️⃣ الجاهزية ومراجعة الورقة",
    ]
)

# =========================================================
# الوحدة 1: ضبط إطار المراجعة والبروتوكول
# =========================================================
with tabs[0]:
    st.subheader("الوحدة 1: ضبط إطار المراجعة (Review Scope & Protocol)")
    topic_input = st.text_area(
        "الموضوع أو السؤال البحثي الأولي",
        placeholder="مثال: Reliability of AI in predicting and designing gene expression regulation technologies",
        height=100,
    )
    col_a, col_b = st.columns(2)
    with col_a:
        inclusion_criteria = st.text_area("معايير القبول (Inclusion Criteria)", height=80)
    with col_b:
        exclusion_criteria = st.text_area("معايير الاستبعاد (Exclusion Criteria)", height=80)

    if st.button("تحليل الموضوع وضبط البروتوكول", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        elif not topic_input.strip():
            st.warning("اكتبي الموضوع أو السؤال البحثي.")
        else:
            with st.spinner("جاري تحليل الموضوع وبناء الإطار..."):
                prompt = f"""
{ANTI_HALLUCINATION_RULE}
Act as an academic systematic review methodologist.
Write scientific titles, axes, keywords, and research questions in {writing_lang}, and write analytical explanations in {explanation_lang}.

Topic: {topic_input}
Review Type: {review_type}
Inclusion Criteria: {inclusion_criteria or "Not specified"}
Exclusion Criteria: {exclusion_criteria or "Not specified"}

Return valid JSON with keys:
- "scientific_domain": string
- "topic_analysis": string
- "research_axes": list of strings
- "keywords": list of strings
- "research_questions": list of strings
- "alternative_titles": list of strings
- "screening_protocol_notes": string
"""
                raw = call_gemini(api_key, prompt, json_mode=True)
                try:
                    st.session_state.protocol = json.loads(raw)
                    st.success("تم إعداد إطار المراجعة بنجاح.")
                except json.JSONDecodeError:
                    st.error("تعذر قراءة JSON، أعيدي المحاولة.")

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
        st.info(p.get("screening_protocol_notes", ""))

# =========================================================
# الوحدة 2: جمع وفرز المراجع (OpenAlex + PRISMA Screening)
# =========================================================
with tabs[1]:
    st.subheader("الوحدة 2: جمع وفرز المراجع (Literature Search & Screening)")
    st.caption("يعتمد على بيانات OpenAlex الفعلية دون اختلاق مراجع أو أرقام DOIs.")

    default_q = ""
    if st.session_state.protocol and st.session_state.protocol.get("keywords"):
        default_q = " ".join(st.session_state.protocol["keywords"][:4])

    search_query = st.text_input("عبارة البحث", value=default_q)
    max_res = st.slider("عدد النتائج", min_value=5, max_value=25, value=10)

    if st.button("بحث في OpenAlex", type="primary"):
        if not search_query.strip():
            st.warning("أدخلي عبارة بحث أولاً.")
        else:
            with st.spinner("جاري جلب المراجع من OpenAlex..."):
                try:
                    found = search_openalex(search_query.strip(), max_res)
                    existing = {r["title"].lower() for r in st.session_state.references}
                    added = 0
                    for item in found:
                        if item["title"].lower() not in existing:
                            st.session_state.references.append(item)
                            existing.add(item["title"].lower())
                            added += 1
                    st.success(f"تم جلب {len(found)} نتيجة وإضافة {added} مرجع جديد.")
                except Exception as e:
                    st.error(f"خطأ أثناء البحث: {e}")

    if st.session_state.references:
        total_n = len(st.session_state.references)
        inc_n = sum(1 for r in st.session_state.references if r["status"] == "Included")
        exc_n = sum(1 for r in st.session_state.references if r["status"] == "Excluded")
        pend_n = sum(1 for r in st.session_state.references if r["status"] == "Pending")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("إجمالي المراجع", total_n)
        m2.metric("Included", inc_n)
        m3.metric("Excluded", exc_n)
        m4.metric("Pending", pend_n)

        st.divider()
        for idx, ref in enumerate(st.session_state.references):
            with st.expander(f"{idx+1}. {ref['title']} ({ref['year']}) — [{ref['status']}]"):
                st.markdown(f"**الباحثون:** {ref['authors'] or 'غير متوفر'}")
                st.markdown(f"**المصدر:** {ref['venue']}")
                st.markdown(f"**DOI:** {ref['doi']}")
                if ref["url"]:
                    st.markdown(f"**الرابط:** {ref['url']}")
                st.markdown(f"**Abstract:** {ref['abstract']}")
                new_st = st.selectbox(
                    "حالة الفرز",
                    ["Included", "Excluded", "Pending"],
                    index=["Included", "Excluded", "Pending"].index(ref.get("status", "Included")),
                    key=f"ref_status_{idx}",
                )
                st.session_state.references[idx]["status"] = new_st

        df_refs = pd.DataFrame(st.session_state.references)
        st.download_button(
            "تحميل جدول الفرز (CSV)",
            data=df_refs.to_csv(index=False).encode("utf-8-sig"),
            file_name="prisma_screening_references.csv",
            mime="text/csv",
        )

# =========================================================
# الوحدة 3: محلل PDF ومصفوفة التوليف (PDF Analyzer & Synthesis Matrix)
# =========================================================
with tabs[2]:
    st.subheader("الوحدة 3: محلل ملفات PDF ومصفوفة التوليف (Synthesis Matrix)")
    st.caption("يحلل النصوص المستخرجة من ملفات PDF التي ترفعينها فقط دون إضافة معلومات خارج النص.")

    uploaded_pdfs = st.file_uploader(
        "ارفعي ورقة بحثية أو أكثر بصيغة PDF",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("تحليل ملفات PDF وبناء مصفوفة التوليف", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        elif not uploaded_pdfs:
            st.warning("ارفعي ملف PDF واحداً على الأقل.")
        else:
            with st.spinner("جاري استخراج النصوص وتحليل الأوراق المرفوعة..."):
                new_records = []
                for pdf_file in uploaded_pdfs:
                    text_content, num_pages = extract_text_from_pdf(pdf_file)
                    if not text_content.strip():
                        new_records.append(
                            {
                                "filename": pdf_file.name,
                                "pages": num_pages,
                                "analysis": "لم يتمكن مستخرج النص من قراءة نص قابل للنسخ من هذا الملف (قد يكون ممسوحاً ضوئياً كصور فقط).",
                            }
                        )
                        continue
                    prompt = f"""
{ANTI_HALLUCINATION_RULE}
Analyze ONLY the following extracted PDF text from "{pdf_file.name}".
Do NOT invent anything missing from the text. Write in {explanation_lang} with key scientific terms in {writing_lang}.

Extract and organize:
1. Summary of Abstract & Introduction/Context
2. Methodology / Review Approach (if stated)
3. Dataset / Benchmarks / Corpus (only if explicitly stated in the text)
4. Key Findings / Reported Outcomes (only as stated in the text)
5. Limitations & Future Work (as stated + critical methodological observations clearly marked as critical evaluation)

PDF Text (truncated to 16,000 chars):
{text_content[:16000]}
"""
                    res_text = call_gemini(api_key, prompt)
                    new_records.append(
                        {
                            "filename": pdf_file.name,
                            "pages": num_pages,
                            "analysis": res_text,
                        }
                    )
                st.session_state.pdf_records = new_records
                st.success(f"تم تحليل {len(new_records)} ملف PDF.")

    if st.session_state.pdf_records:
        st.divider()
        for rec in st.session_state.pdf_records:
            with st.expander(f"📄 {rec['filename']} ({rec['pages']} صفحات)", expanded=True):
                st.markdown(rec["analysis"])

        if st.button("توليد جدول مقارنة توليفي (Comparison Matrix)"):
            if not api_key.strip():
                st.error("أدخلي مفتاح Gemini API أولاً.")
            else:
                with st.spinner("جاري بناء جدول المقارنة..."):
                    ctx = "\n\n".join(
                        f"File: {r['filename']}\n{r['analysis']}" for r in st.session_state.pdf_records
                    )
                    comp_prompt = f"""
{ANTI_HALLUCINATION_RULE}
Create a markdown comparison table summarizing ONLY the analyzed PDFs below.
Columns: Study/File | Focus/Scope | Method/Approach | Reported Findings/Limits | Critical Notes.
Use "غير مذكور في النص" wherever an item is absent. Language: {explanation_lang}.

Data:
{ctx[:16000]}
"""
                    st.markdown("### جدول المقارنة التوليفي")
                    st.markdown(call_gemini(api_key, comp_prompt))

# =========================================================
# الوحدة 4: كاشف الفجوات البحثية (Research Gap Detector)
# =========================================================
with tabs[3]:
    st.subheader("الوحدة 4: كاشف الفجوات البحثية (Research Gap Detector)")
    st.caption("يرصد المشكلات غير المحلولة، حدود المنهجيات، والتناقضات بناءً على المصادر والبيانات المتوفرة.")

    extra_notes = st.text_area(
        "ملاحظات إضافية أو محاور تودين التركيز عليها لكشف الفجوات (اختياري)",
        height=90,
    )

    if st.button("كشف الفجوات البحثية", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        else:
            with st.spinner("جاري تحليل الفجوات والحدود المنهجية..."):
                ctx = build_grounding_context()
                gap_prompt = f"""
{ANTI_HALLUCINATION_RULE}
You are an expert in systematic reviews and identifying research gaps.
Based ONLY on the context below (and without inventing external citations, DOIs, or datasets), identify:
1. Unresolved Problems & Open Challenges
2. Methodological Limitations & Evaluation/Benchmark Gaps
3. Contradictions or Inconsistencies Across Sources
4. Candidate Research Gaps for Future Review/Investigation (clearly framed as hypotheses/gaps to investigate, NOT guaranteed facts)

Write in {explanation_lang} with key terms in {writing_lang}.
Additional user focus: {extra_notes or "None"}

Context:
{ctx}
"""
                st.session_state.gaps_report = call_gemini(api_key, gap_prompt)

    if st.session_state.gaps_report:
        st.divider()
        st.markdown(st.session_state.gaps_report)

# =========================================================
# الوحدة 5: مساعد الكتابة الأكاديمية (Writing Assistant)
# =========================================================
with tabs[4]:
    st.subheader("الوحدة 5: مساعد الكتابة الأكاديمية (Writing Assistant)")
    st.caption("يصيغ مقاطع مقال المراجعة بالإنجليزية أو الفرنسية مع شرح بالعربية والالتزام التام بالمصادر.")

    section_choice = st.selectbox(
        "القسم المطلوب صياغته",
        [
            "Introduction & Motivation",
            "Review Methodology / Search & Screening Strategy",
            "Thematic Synthesis / Comparative Analysis",
            "Research Gaps & Future Directions",
            "Conclusion",
        ],
    )
    section_instructions = st.text_area(
        "النقاط أو الأفكار المطلوب تغطيتها في هذا المقطع",
        placeholder="حددي الفكرة الأساسية، المراجع المقبولة التي تريدين الاعتماد عليها، أو الأسلوب المطلوب...",
        height=100,
    )

    if st.button("صياغة المقطع الأكاديمي", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        else:
            with st.spinner("جاري صياغة المقطع ومراجعة التزامه بالمصادر..."):
                ctx = build_grounding_context()
                write_prompt = f"""
{ANTI_HALLUCINATION_RULE}
Draft the "{section_choice}" section for a {review_type} in academic {writing_lang}.
Then provide a clear explanation of the structure and choices in {explanation_lang}.
Only cite/reference works that appear in the provided context. Never invent a reference or metric.

Instructions: {section_instructions or "Follow standard review structure based on available context."}

Available Context:
{ctx}
"""
                st.session_state.draft_output = call_gemini(api_key, write_prompt)

    if st.session_state.draft_output:
        st.divider()
        st.markdown(st.session_state.draft_output)

# =========================================================
# الوحدة 6: المشرف الأكاديمي الذكي (AI Research Supervisor)
# =========================================================
with tabs[5]:
    st.subheader("الوحدة 6: المشرف الأكاديمي الذكي (AI Research Supervisor)")
    st.caption("يقدم توجيهاً منهجياً لمقال المراجعة ويشرح أسباب التعديلات المقترحة بوضوح.")

    supervisor_question = st.text_area(
        "اسألي المشرف أو الصقي مقطعاً ليشرح لكِ منهجيته وأسباب التعديلات المقترحة",
        placeholder="مثال: كيف أبرر استبعاد بعض الدراسات في مقال Review؟ أو راجعي هذه الفقرة واشرحي سبب التعديلات...",
        height=110,
    )

    if st.button("استشارة المشرف الأكاديمي", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        elif not supervisor_question.strip():
            st.warning("اكتبي سؤالك أو المقطع المطلوب توجيهه.")
        else:
            with st.spinner("جاري إعداد التوجيه المنهجي..."):
                ctx = build_grounding_context()
                sup_prompt = f"""
{ANTI_HALLUCINATION_RULE}
Act as a rigorous, constructive academic supervisor specialized in Review Articles and Systematic Reviews.
Answer in {explanation_lang} (with {writing_lang} terminology where appropriate).
Always explain the methodological rationale ("لماذا / Rationale") behind any suggestion or revision.

User Query / Passage:
{supervisor_question}

Project Context:
{ctx}
"""
                st.session_state.supervisor_notes = call_gemini(api_key, sup_prompt)

    if st.session_state.supervisor_notes:
        st.divider()
        st.markdown(st.session_state.supervisor_notes)

# =========================================================
# الوحدة 7: استوديو التنسيق العلمي (Scientific Formatting Studio)
# =========================================================
with tabs[6]:
    st.subheader("الوحدة 7: استوديو التنسيق العلمي (Scientific Formatting Studio)")
    target_venue = st.selectbox(
        "القالب أو الجهة المستهدفة",
        [
            "IEEE Conference / Journal Template",
            "Elsevier / Springer / MDPI Review Manuscript",
            "PRISMA-Aligned Systematic Review Structure",
            "Custom Venue / Conference Guidelines",
        ],
    )
    custom_rules = st.text_area(
        "تعليمات إضافية للقالب (عدد الصفحات، أسلوب التوثيق، أقسام مطلوبة...)",
        height=80,
    )

    if st.button("توليد دليل التنسيق والهيكلة", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        else:
            with st.spinner("جاري إعداد دليل التنسيق..."):
                fmt_prompt = f"""
{ANTI_HALLUCINATION_RULE}
Provide a practical formatting and structural preparation guide for a {review_type} targeting: "{target_venue}".
Include:
1. Recommended Section Order & Purpose
2. Citation, Table, and Figure Formatting Rules (without inventing template rules not standard to the venue; note exact venue verification if custom)
3. LaTeX / Document Organization Tips if applicable

Additional venue rules: {custom_rules or "None"}
Language: {explanation_lang} (with {writing_lang} headings/terms).
"""
                st.session_state.formatting_guide = call_gemini(api_key, fmt_prompt)

    if st.session_state.formatting_guide:
        st.divider()
        st.markdown(st.session_state.formatting_guide)

# =========================================================
# الوحدة 8: الجاهزية للنشر ومراجعة الورقة الكاملة (Readiness & Strict Paper Review)
# =========================================================
with tabs[7]:
    st.subheader("الوحدة 8: جاهزية النشر ومراجعة الورقة الكاملة (Strict Supervisor Critique)")
    st.caption(
        "فحص الجاهزية قبل الإرسال + تقييم صارم لورقة بحثية كتبتِها بنفسكِ ومناقشة الفجوات البحثية."
    )

    mode_8 = st.radio(
        "اختاري وضع العمل في هذه الوحدة",
        [
            "مراجعة وتقييم ورقة بحثية كتبتُها بالكامل (Strict Paper & Gap Critique)",
            "فحص الجاهزية للنشر (Pre-Submission Readiness Checklist)",
        ],
    )

    manuscript_text = st.text_area(
        "الصقي نص الورقة البحثية (أو أجزاءها الرئيسية) هنا لتقييمها بصرامة",
        height=200,
        placeholder="الصقي العنوان، الملخص، المقدمة، المنهجية، التحليل/المناقشة، الفجوات البحثية، والخاتمة...",
    )

    if st.button("بدء التقييم الصارم / فحص الجاهزية", type="primary"):
        if not api_key.strip():
            st.error("أدخلي مفتاح Gemini API في الشريط الجانبي أولاً.")
        elif mode_8.startswith("مراجعة") and not manuscript_text.strip():
            st.warning("الصقي نص الورقة البحثية أولاً ليتمكن المشرف من تقييمها.")
        else:
            with st.spinner("جاري فحص الورقة بدقة وصرامة أكاديمية..."):
                ctx = build_grounding_context()
                if mode_8.startswith("مراجعة"):
                    rev_prompt = f"""
{ANTI_HALLUCINATION_RULE}
You are a strict, thorough academic reviewer and PhD-level supervisor evaluating a paper written by the author.
Do NOT flatter or give generic praise. Do NOT invent citations or claims not in the text.
Write in {explanation_lang} (with {writing_lang} academic terms).

Evaluate rigorously across these points:
1. Overall Critical Verdict & Major Weaknesses (نقاط الضعف الجوهرية)
2. Research Gaps Evaluation: Are the stated gaps genuinely supported, specific, non-trivial, and distinct from existing literature? Where is the gap formulation weak or overstated?
3. Structure, Argumentation & Methodological Rigor (قوة الحجة والمنهجية)
4. Claim-to-Evidence & Reference Grounding Check (أي ادعاءات غير مدعومة أو مبالغ فيها)
5. Actionable Revision Roadmap (خطوات عملية مرتبة بالأولوية لتحسين الورقة قبل التقديم)

Author's Paper:
{manuscript_text[:18000]}

Optional Project Context:
{ctx[:6000]}
"""
                else:
                    rev_prompt = f"""
{ANTI_HALLUCINATION_RULE}
Perform a rigorous pre-submission readiness audit for a {review_type} based on the provided manuscript and project state.
Write in {explanation_lang}.

Include:
1. Completeness & Structural Checklist (العناوين، الأسئلة البحثية، المنهجية، الجداول، المراجع، الخاتمة)
2. Potential Reviewer Red Flags (ما الذي قد يرفضه المحكمون أو يشككون فيه)
3. Final Pre-Submission Verification Steps

Manuscript (if provided):
{manuscript_text[:15000] if manuscript_text.strip() else "No full manuscript pasted yet."}

Project Context:
{ctx[:6000]}
"""
                st.session_state.paper_review_report = call_gemini(api_key, rev_prompt)

    if st.session_state.paper_review_report:
        st.divider()
        st.markdown(st.session_state.paper_review_report)
