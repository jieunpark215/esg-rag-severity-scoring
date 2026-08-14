# RAG & LLM 기반 ESG 이슈 분석 시스템

ESG 관련 뉴스와 기업 공시를 자동으로 수집하고, RAG(Retrieval-Augmented Generation)를 통해 관련 문서를 검색한 뒤, 대규모 언어 모델(LLM)을 활용하여 ESG 이슈와 위험도를 분석하는 시스템입니다.

---

## 사용 기술

| 구분 | 기술 |
| --- | --- |
| 언어 | Python |
| 데이터 수집 | 네이버 뉴스 Open API, OpenDART API |
| 데이터 처리 | Pandas |
| 임베딩 | Sentence Transformers |
| 벡터 검색 | FAISS |
| LLM | OpenAI GPT-4o mini |
| 시각화 | Streamlit |

---

## 분석 결과

### 시스템 아키텍처

<p align="center">
<img src="images/system_architecture.png" width="900">
</p>

### 대시보드

<p align="center">
<img src="images/dashboard1.png" width="900">
</p>

<p align="center">
<img src="images/dashboard2.png" width="900">
</p>

<p align="center">
<img src="images/dashboard3.png" width="900">
</p>

---

## 프로젝트 목적

## 프로젝트 목적

본 프로젝트는 **POSCO홀딩스**를 사례 기업으로 선정하여 ESG 관련 뉴스와 기업 공시를 통합 분석하는 시스템을 개발했습니다.

네이버 뉴스 Open API와 OpenDART API를 통해 ESG 관련 데이터를 자동으로 수집하고, RAG(Retrieval-Augmented Generation)를 기반으로 관련 문서를 검색한 뒤, 대규모 언어 모델(LLM)을 활용하여 ESG 이슈를 분류하고 심각도(Severity Score)를 정량적으로 평가할 수 있도록 구현했습니다.

---

## 만든 사람

**박지은**

- GitHub: https://github.com/jieunpark215
- Velog: https://velog.io/@parkjieun

---

## 참고 자료

- 네이버 뉴스 Open API
- OpenDART API
- Streamlit
- Sentence Transformers
- FAISS
- OpenAI API