# app.py

import os
import json
import datetime as dt

import streamlit as st
import pandas as pd
import numpy as np
import faiss
import altair as alt
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------------------------------------
# 0. OpenAI 클라이언트 (OPENAI_API_KEY 사용)
# ---------------------------------------
client = OpenAI(api_key="OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4.1-mini"

# ---------------------------------------
# 1. 데이터 로딩
# ---------------------------------------
@st.cache_data
def load_data(csv_path: str = "cache_merged_esg.csv"):
    df = pd.read_csv(csv_path)

    # 날짜 컬럼 dt → datetime 변환
    if "dt" in df.columns:
        df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    else:
        st.error("dt 컬럼을 찾을 수 없습니다. CSV에 dt(날짜) 컬럼이 있는지 확인하세요.")

    # 임베딩용 텍스트: clean_text → summary → title 순으로 보완
    df["text_for_embed"] = (
        df.get("clean_text", "")
        .fillna(df.get("summary", ""))
        .fillna(df.get("title", ""))
        .fillna("")
    )

    # 결측값 최소화
    if "esg_tag" not in df.columns:
        df["esg_tag"] = "unknown"
    if "severity_ai" not in df.columns:
        df["severity_ai"] = 0.0
    if "tone" not in df.columns:
        df["tone"] = "unknown"

    return df


# ---------------------------------------
# 2. 임베딩 모델 + FAISS 인덱스 빌드 (캐시)
# ---------------------------------------
@st.cache_resource
def build_embed_and_index(texts, cache_dir="faiss_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    emb_path = os.path.join(cache_dir, "embeddings.npy")
    index_path = os.path.join(cache_dir, "faiss.index")

    # 1) 캐시가 있으면: 바로 로드
    if os.path.exists(emb_path) and os.path.exists(index_path):
        embs = np.load(emb_path).astype("float32")
        faiss.normalize_L2(embs)
        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embs)

        model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        return model, embs, index

    # 2) 캐시가 없으면: 처음 한 번만 계산
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    embs = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")

    faiss.normalize_L2(embs)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # 디스크에 저장
    np.save(emb_path, embs)
    faiss.write_index(index, index_path)

    return model, embs, index


# ---------------------------------------
# 3. 의미기반 검색 함수 (FAISS)
# ---------------------------------------
def semantic_search(query: str, model, index, df, top_k: int = 30):
    # 질의가 비어 있으면 그냥 원본 df 반환
    if not query.strip():
        return df.copy()

    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)

    D, I = index.search(q_emb, top_k)
    scores = D[0]
    idxs = I[0]

    rows = []
    for score, idx in zip(scores, idxs):
        row = df.iloc[int(idx)].copy()
        row["similarity"] = float(score)
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=list(df.columns) + ["similarity"])

    result = pd.DataFrame(rows)
    return result


# ---------------------------------------
# 4. 질의 파싱 (기업/기간/키워드/의도 추출)
# ---------------------------------------
def parse_user_query(query: str):
    """
    사용자 자연어 질의를 JSON 구조로 파싱.
    company, period, esg_keywords, intent 등을 추출.
    period는 상대기간으로,
      - "recent_6_months"
      - "recent_3_months"
      - "recent_1_year"
      - null
    중 하나로만 반환.
    """
    default_result = {
        "companies": [],
        "start_date": None,
        "end_date": None,
        "period": None,
        "esg_keywords": [],
        "intent": "summary",
    }

    if not query.strip():
        return default_result

    system_prompt = (
        "너는 한국어 금융·ESG 애널리스트 어시스턴트다. "
        "사용자의 질문에서 기업명, 기간, ESG 관련 키워드, 사용 의도를 구조화하여 JSON으로만 출력하라. "
        "특히 기간은 (1) start_date/end_date 절대 날짜 또는 "
        "(2) recent_6_months / recent_3_months / recent_1_year 중 하나의 period로 표현한다."
    )

    user_prompt = f"""
질문: {query}

다음 JSON 형식으로만 답해라 (설명 문장 절대 쓰지 말 것).

{{
  "companies": ["기업명1", "기업명2"],   // 없으면 빈 배열
  "start_date": "YYYY-MM-DD" 또는 null,
  "end_date": "YYYY-MM-DD" 또는 null,
  "period": "recent_6_months" 또는 "recent_3_months" 또는 "recent_1_year" 또는 null,
  "esg_keywords": ["탄소배출", "환경오염", ...],
  "intent": "summary" 또는 "risk_focus" 또는 "comparison" 또는 "other"
}}
    """

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    try:
        data = json.loads(resp.choices[0].message.content)
    except Exception:
        data = default_result

    if "period" not in data:
        data["period"] = None
    return data


# ---------------------------------------
# 5. 개별 기사에 대한 ESG 정량 평가
# ---------------------------------------
def llm_score_document(row: pd.Series, query_info: dict):
    """
    단일 기사에 대해:
    - ESG 분류(E/S/G/mixed/none)
    - E/S/G별 점수 (0~3)
    - total_severity (0~9)
    - key_sentences (2~3개)
    를 JSON으로 받아온다.
    """
    title = row.get("title", "")
    text = row.get("clean_text", row.get("summary", ""))
    date_str = str(row.get("dt", ""))[:10]

    qi = query_info

    scoring_rules = """
[심각도 계산 규칙]

각 점수를 0~3 사이 정수로 부여한다. 기준은 다음과 같다.

0점: 관련 리스크 거의 없음 또는 단순 홍보/일반 소식
1점: 잠재적/경미한 리스크 (회사 실적이나 평판에 큰 영향은 적음)
2점: 중간 수준의 리스크 (규제, 평판, 비용 증가 등 가시적 영향 가능)
3점: 매우 큰 리스크 (법적 제재, 대규모 사고, ESG 등급 강등 가능 수준)

- E_score: 환경(탄소배출, 오염, 에너지, 자원, 기후) 관련 리스크 정도
- S_score: 사회(안전사고, 인권, 지역사회, 노동, 고객/협력사) 리스크 정도
- G_score: 지배구조(이사회, 오너리스크, 회계부정, 내부통제) 리스크 정도

total_severity = E_score + S_score + G_score (0~9)
"""

    prompt = f"""
너는 기관투자자 대상 한국 기업 ESG 리스크 분석가다.

[사용자 질의 정보]
- 회사 후보: {qi.get("companies", [])}
- ESG 키워드: {qi.get("esg_keywords", [])}
- 의도: {qi.get("intent", "")}

[문서 정보]
- 날짜: {date_str}
- 제목: {title}
- 본문: {text}

위 내용만을 기준으로 ESG 리스크를 평가하라.

{scoring_rules}

다음 JSON 형식으로만 답해라.

{{
  "esg_category": "E" 또는 "S" 또는 "G" 또는 "mixed" 또는 "none",
  "E_score": 0~3 정수,
  "S_score": 0~3 정수,
  "G_score": 0~3 정수,
  "total_severity": 0~9 정수,
  "key_sentences": ["기사에서 인용한 중요한 문장1", "문장2", "문장3"],
  "reason": "점수를 이렇게 준 이유를 2~3문장으로 요약"
}}
    """

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    try:
        data = json.loads(resp.choices[0].message.content)
    except Exception:
        data = {
            "esg_category": "none",
            "E_score": 0,
            "S_score": 0,
            "G_score": 0,
            "total_severity": 0,
            "key_sentences": [],
            "reason": "",
        }

    return data


def llm_summarize_top_docs(top_docs: pd.DataFrame, query_info: dict):
    """
    TOP-N 문서 전체를 하나의 ESG 리포트로 요약하는 LLM 호출.
    """
    docs_context = []

    for _, row in top_docs.iterrows():
        if pd.notna(row.get("dt")):
            try:
                date_str = str(row["dt"].date())
            except Exception:
                date_str = str(row.get("dt"))
        else:
            date_str = ""

        text_src = row.get("clean_text")
        if not isinstance(text_src, str):
            text_src = row.get("summary")
        if not isinstance(text_src, str):
            text_src = ""
        text_src = str(text_src)
        text_snippet = text_src[:400]

        sev_val = row.get("severity_final", 0.0)
        try:
            sev_val = float(sev_val)
        except Exception:
            sev_val = 0.0

        docs_context.append(
            {
                "date": date_str,
                "title": row.get("title", ""),
                "esg_category": row.get("esg_llm", "none"),
                "severity_final": sev_val,
                "summary": text_snippet,
                "url": row.get("url", ""),
            }
        )

    context_json = json.dumps(docs_context, ensure_ascii=False, indent=2)
    qi_str = json.dumps(query_info, ensure_ascii=False)

    prompt = f"""
너는 한국 대형 기관투자자의 ESG 애널리스트이다.

[사용자 질의 정보]
{qi_str}

[문서 요약 정보]
{context_json}

개별 기사 설명은 하지 말고, 전체적으로 어떤 ESG 이슈와 리스크가 중요한지 요약하라.

다음 JSON 형식으로만 출력:

{{
  "overall_comment": "",
  "overall_key_sentences": [],
  "esg_focus": "",
  "representative_urls": []
}}
"""

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    try:
        data = json.loads(resp.choices[0].message.content)
    except Exception:
        data = {
            "overall_comment": "",
            "overall_key_sentences": [],
            "esg_focus": "mixed",
            "representative_urls": [],
        }

    return data



# ---------------------------------------
# 6. Streamlit UI
# ---------------------------------------
def main():
    st.set_page_config(
        page_title="ESG 이슈 자동분석 서비스",
        layout="wide",
    )

    st.title("📊 ESG 이슈 자동분석 서비스")

    # 6-1) 데이터 로딩 & 임베딩 인덱스 준비
    df = load_data()
    #st.caption(f"데이터 행 개수: {len(df):,}건")

    with st.spinner("임베딩 및 검색 인덱스를 준비하는 중입니다..."):
        embed_model, embeddings, index = build_embed_and_index(
            df["text_for_embed"].tolist()
        )

    # ---------------------------
    # SIDEBAR
    # ---------------------------
    # --- 사이드바 텍스트 크기 조정 CSS ---
    # ---------------------------
# SIDEBAR
# ---------------------------
# 제목
    st.sidebar.markdown(
        "<h2 style='font-size:26px; font-weight:700; text-align:center; "
        "margin-bottom:24px;'>검색 / 필터 설정</h2>",
        unsafe_allow_html=True,
    )

    # ===== 1) 질문 라벨 (폰트 19, 중앙 정렬) =====
    st.sidebar.markdown(
        "<p style='font-size:15px; font-weight:600; text-align:center; "
        "margin-bottom:6px;'>ESG에 관한 내용을 질문해보세요.</p>",
        unsafe_allow_html=True,
    )

    # 실제 입력창 (라벨은 감춤)
    user_query = st.sidebar.text_input(
        "ESG에 관한 내용을 질문해보세요.",
        value="",
        placeholder="내용을 입력하세요.",
        label_visibility="collapsed",   # ← 기본 라벨 숨기기
        key="esg_input",
    )

    # 간격 띄우기
    st.sidebar.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)

    # ===== 2) TOP-N 라벨 (폰트 19, 중앙 정렬) =====
    st.sidebar.markdown(
        "<p style='font-size:19px; font-weight:600; text-align:center; "
        "margin-bottom:6px;'>분석할 문서 개수 (TOP-N)</p>",
        unsafe_allow_html=True,
    )

    # 슬라이더 (라벨 숨기기)
    top_n = st.sidebar.slider(
        "분석할 문서 개수 (TOP-N)",
        min_value=5,
        max_value=30,
        step=5,
        value=10,
        help="값이 클수록 더 많은 문서를 분석하지만 시간과 비용이 늘어납니다.",
        label_visibility="collapsed",   # ← 기본 라벨 숨기기
        key="topn_slider",
    )

    # 버튼 위 간격
    st.sidebar.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)

    # 버튼 (가로 꽉 채우기 → 시각적으로 가운데 느낌)
    run_button = st.sidebar.button("🔍 검색 및 분석 실행", use_container_width=True)        # -----------------------------------
    # MAIN 영역 - 결과 출력
    # -----------------------------------
    if not run_button:
        st.info("왼쪽에서 질문을 입력한 뒤 **[🔍 검색 및 분석 실행]** 버튼을 눌러주세요.")
        return

    # 1) 의미 기반 검색 (FAISS, 후보 Top-K)
    candidate_k = min(top_n * 4, len(df))
    with st.spinner("의미 기반 검색 중..."):
        search_df = semantic_search(user_query, embed_model, index, df, top_k=candidate_k)

    if search_df.empty:
        st.warning("검색 결과가 없습니다. 질문을 조금 다르게 써보거나 데이터를 확인해보세요.")
        return

    # 2) 사용자 질의 파싱
    with st.spinner("질의 내용을 분석하는 중입니다..."):
        query_info = parse_user_query(user_query)

    filtered = search_df.copy()

    # 2-1) 자연어에서 파악한 기간/상대기간으로 필터링
    if "dt" in filtered.columns:
        today = dt.date.today()
        start_date = None
        end_date = None

        # 1) 절대 날짜
        if query_info.get("start_date"):
            try:
                start_date = pd.to_datetime(query_info["start_date"]).date()
            except Exception:
                start_date = None

        if query_info.get("end_date"):
            try:
                end_date = pd.to_datetime(query_info["end_date"]).date()
            except Exception:
                end_date = None

        # 2) 상대 기간(period)
        period = query_info.get("period")

        if start_date is None and end_date is None:
            if period == "recent_6_months":
                end_date = today
                start_date = today - dt.timedelta(days=180)
            elif period == "recent_3_months":
                end_date = today
                start_date = today - dt.timedelta(days=90)
            elif period == "recent_1_year":
                end_date = today
                start_date = today - dt.timedelta(days=365)

        # 3) 둘 다 None이면 기본 최근 1년
        if start_date is None and end_date is None:
            end_date = today
            start_date = today - dt.timedelta(days=365)

        if start_date:
            filtered = filtered[filtered["dt"].dt.date >= start_date]

        if end_date:
            filtered = filtered[filtered["dt"].dt.date <= end_date]

        if filtered.empty:
            st.warning("기간 조건을 적용하니 남는 문서가 없습니다. 질문을 조금 더 넓게 적어보세요.")
            return

    # -----------------------------
    # 3) TOP-N 문서 선정 및 LLM 정량 분석
    # -----------------------------
    if "similarity" in filtered.columns:
        filtered = filtered.sort_values("similarity", ascending=False)

    top_docs = filtered.head(top_n).copy().reset_index(drop=True)

    # 3-2) 각 문서별 ESG 분류 + 정량 심각도 + 근거문장
    results = []
    with st.spinner("ESG 분류 및 심각도 평가 중입니다..."):
        for _, row in top_docs.iterrows():
            r = llm_score_document(row, query_info)
            results.append(r)

    top_docs["esg_llm"] = [r["esg_category"] for r in results]
    top_docs["E_score"] = [r["E_score"] for r in results]
    top_docs["S_score"] = [r["S_score"] for r in results]
    top_docs["G_score"] = [r["G_score"] for r in results]
    top_docs["severity_llm"] = [r["total_severity"] for r in results]
    top_docs["llm_reason"] = [r["reason"] for r in results]
    top_docs["llm_key_sentences"] = [r["key_sentences"] for r in results]

    # -----------------------------
    # 4) 관련도·최신성·위험도의 가중합으로 최종 심각도 계산
    # -----------------------------
    # (1) 관련도
    rel_raw = top_docs["similarity"].fillna(0.0)
    rel_min, rel_max = rel_raw.min(), rel_raw.max()
    if rel_max > rel_min:
        relevance = (rel_raw - rel_min) / (rel_max - rel_min)
    else:
        relevance = pd.Series(0.5, index=top_docs.index)

    # (2) 위험도: 0~9 → 0~1
    risk = top_docs["severity_llm"].fillna(0.0) / 9.0
    risk = risk.clip(lower=0.0, upper=1.0)

    # (3) 최신성
    today_ts = pd.Timestamp.today().normalize()
    if "dt" in top_docs.columns and top_docs["dt"].notna().any():
        age_days = (today_ts - top_docs["dt"].dt.normalize()).dt.days
        age_days = age_days.clip(lower=0)
        max_age = max(age_days.max(), 1)
        recency = 1.0 - (age_days / max_age)
        recency = recency.clip(lower=0.0, upper=1.0)
        recency = recency.fillna(0.5)
    else:
        recency = pd.Series(0.5, index=top_docs.index)

    # (4) 가중치
    W_REL = 0.3
    W_REC = 0.2
    W_RISK = 0.5

    score_01 = W_REL * relevance + W_REC * recency + W_RISK * risk

    top_docs["relevance_factor"] = relevance
    top_docs["risk_factor"] = risk
    top_docs["recency_factor"] = recency
    top_docs["severity_final"] = 10.0 * score_01

    # -----------------------------
    # 5) 날짜별 평균 심각도 추이 그래프
    # -----------------------------
    st.markdown("<div style='margin-top:32px;'></div>", unsafe_allow_html=True)
    st.subheader("📈 날짜별 평균 심각도 추이")

    trend_df = (
        top_docs.dropna(subset=["dt"])
        .assign(date=lambda x: x["dt"].dt.date)
        .groupby("date")["severity_final"]
        .mean()
        .sort_index()
    )

    if not trend_df.empty:
        st.line_chart(trend_df)
    else:
        st.write("그래프를 그릴 수 있는 데이터가 충분하지 않습니다.")

    # -----------------------------
    # 6) 통합 ESG 리포트 + 심각도 시각화
    # -----------------------------
    avg_E = top_docs["E_score"].mean()
    avg_S = top_docs["S_score"].mean()
    avg_G = top_docs["G_score"].mean()
    overall_sev = top_docs["severity_final"].mean()

    with st.spinner("통합 분석하는 중입니다..."):
        summary = llm_summarize_top_docs(top_docs, query_info)

    esg_focus = summary.get("esg_focus", "mixed")
    overall_comment = summary.get("overall_comment", "")
    key_sents = summary.get("overall_key_sentences", []) or []
    # risk_comment는 요청에 따라 사용하지 않음
    rep_urls = summary.get("representative_urls", []) or []

    # 대표 URL이 없으면 top_docs에서 보완
    if not rep_urls:
        rep_urls = [
            u for u in top_docs["url"].dropna().unique().tolist()
            if isinstance(u, str) and u
        ][:5]
    st.markdown("<div style='margin-top:32px;'></div>", unsafe_allow_html=True) 
    st.subheader("📘 통합 ESG 리포트")

    col1, col2 = st.columns([3, 1])

    with col1:
        # 1) ESG 초점 영역
        st.markdown(
            "<h3 style='font-size:24px;'>1) ESG 초점 영역</h3>",
            unsafe_allow_html=True
        )

        # esg_focus 문자열을 E/S/G 기준으로 자동 분리
        parts = []
        text = str(esg_focus)

        # 패턴 기반 자동 분리
        import re
        matches = re.split(r"(환경\(E\)|사회\(S\)|지배구조\(G\))", text)

        cleaned_blocks = []
        current_header = ""

        for chunk in matches:
            chunk = chunk.strip()
            if chunk in ["환경(E)", "사회(S)", "지배구조(G)"]:
                current_header = chunk
            else:
                if current_header and chunk:
                    cleaned_blocks.append(f"{current_header}: {chunk}")
                    current_header = ""

        # 출력
        if cleaned_blocks:
            for item in cleaned_blocks:
                st.write(f"- {item}")
        else:
            # 혹시 분리가 안 될 경우 전체를 한 줄로 출력
            st.write(f" {esg_focus}")
        # 2) 정량 심각도 해석
        st.markdown(
            "<h3 style='font-size:24px; margin-top:32px;'>2) 정량 심각도 분석</h3>",
            unsafe_allow_html=True
        )

            # ⭐ 평균 통합 심각도 바 차트
        st.markdown(
            "<div style='margin-top:16px;'><b>평균 통합 심각도 (0–10)</b></div>",
            unsafe_allow_html=True
        )

        # label 제거 → severity만 사용
        sev_df = pd.DataFrame({"severity": [overall_sev]})

        bar = (
            alt.Chart(sev_df)
            .mark_bar()
            .encode(
                x=alt.X(
                    "severity:Q",
                    scale=alt.Scale(domain=[0, 10]),
                    title=None
                ),
                # y축 라벨을 완전히 제거
                y=alt.value(20),

                color=alt.Color(
                    "severity:Q",
                    scale=alt.Scale(
                        domain=[0, 3, 7, 10],
                        range=["#4CAF50", "#FFC107", "#FF9800", "#F44336"],
                    ),
                    legend=None,
                ),
            )
            .properties(
                height=50,
                width="container"   # 가로폭을 컨테이너에 맞춤
            )
        )

        # 좌우 풀폭 반영
        st.altair_chart(bar, use_container_width=True)

        st.caption(f"현재 평균: **{overall_sev:.2f} / 10**")
        st.write(
            "- 통합 심각도(severity_final)는 **관련도·최신성·위험도**를 "
            "**0.3 / 0.2 / 0.5** 비율로 가중합한 값입니다."
        )
        st.write(
            "- 대략 **0–3: Low** / **3–7: Medium** / **7–10: High** 수준으로 해석할 수 있습니다."
        )


        # 3) 요약 코멘트
        st.markdown(
            "<h3 style='font-size:24px; margin-top:32px;'>3) 요약 코멘트</h3>",
            unsafe_allow_html=True
        )
        st.write(overall_comment)


        # 4) 통합 근거 문장 & 대표 출처 링크
        st.markdown(
            "<h3 style='font-size:24px; margin-top:32px;'>4) 통합 근거 문장 & 출처 링크</h3>",
            unsafe_allow_html=True
        )

        if key_sents:
            for i, s in enumerate(key_sents):
                if rep_urls and i < len(rep_urls):
                    url = rep_urls[i]
                    st.markdown(f"- {s}  ([출처 {i+1}]({url}))")
                else:
                    st.markdown(f"- {s}")
        else:
            st.write("- (근거 문장을 별도로 제시하지 않았습니다.)")

if __name__ == "__main__":
    main()
