# ESG Issue Analysis using RAG & LLM

An ESG issue analysis system that automatically collects ESG-related news and corporate disclosures, retrieves relevant documents using RAG, and analyzes ESG risks using Large Language Models (LLMs).

---

## Technologies

| Category | Technologies |
| --- | --- |
| Language | Python |
| Data Collection | Naver News Open API, DART Open API |
| Data Processing | Pandas |
| Embedding | Sentence Transformers |
| Vector Search | FAISS |
| LLM | OpenAI GPT-4o mini |
| Visualization | Streamlit |

---

## Overview

### System Architecture

<p align="center">
<img src="images/system_architecture.png" width="900">
</p>

### Dashboard

<p align="center">
<img src="images/dashboard1.png" width="900">
</p>
<p align="center">
<img src="images/dashboard2.png" width="900">
</p>
<img src="images/dashboard3.png" width="900">
</p>

---

## Motivation

This project was developed to automate ESG issue analysis by integrating corporate disclosures and news articles into a unified retrieval pipeline.

By combining Retrieval-Augmented Generation (RAG) with Large Language Models (LLMs), the system retrieves relevant documents, classifies ESG issues, and quantifies ESG risk through a severity scoring framework.

---

## Author

**Jieun Park**

- GitHub: https://github.com/jieunpark215
- Blog: https://velog.io/@parkjieun

---

## Acknowledgements

- Naver News Open API
- OpenDART API
- Streamlit
- Sentence Transformers
- FAISS
- OpenAI API