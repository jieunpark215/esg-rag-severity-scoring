import os
import io
import sys
import json
import time
import zipfile
import shutil
import datetime
import requests
import re
from bs4 import BeautifulSoup
from tqdm import tqdm
from urllib.parse import urljoin

# ==================== 설정 ====================
API_KEY = "DART_API_KEY"
CORP_CODE = "00155319"  # 포스코홀딩스
KEYWORD = "재생에너지"  # 찾을 키워드
START_DATE = "20250501"
END_DATE = "20251101"
SAVE_JSON_PATH = "dart_posco_재생에너지_summary.json"
SAVE_DIR = "dart_docs_summary"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
TIMEOUT = 30
# ==============================================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_dart_list(page_no=1, page_count=100):
    url = (
        f"https://opendart.fss.or.kr/api/list.json?crtfc_key={API_KEY}"
        f"&corp_code={CORP_CODE}&bgn_de={START_DATE}&end_de={END_DATE}"
        f"&page_no={page_no}&page_count={page_count}"
    )
    try:
        res = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
        data = res.json()
        if data.get("status") != "000":
            print("DART 요청 실패:", data.get("message"))
            return []
        return data.get("list", [])
    except Exception as e:
        print("get_dart_list 오류:", e)
        return []

def extract_text_from_html_string(html_str):
    try:
        soup = BeautifulSoup(html_str, "html.parser")

        # body 기준으로만 텍스트 추출 (중첩 div/p 반복 방지)
        body = soup.find("body")
        text = body.get_text(separator='\n') if body else soup.get_text(separator='\n')

        # 불필요한 공백 정리
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text
    except Exception:
        return ""

def download_document_response(rcept_no):
    url = f"https://opendart.fss.or.kr/api/document.xml?crtfc_key={API_KEY}&rcept_no={rcept_no}"
    try:
        res = requests.get(url, timeout=TIMEOUT, headers=HEADERS, stream=True)
        return res.status_code, res.headers.get('Content-Type', ''), res.content, None
    except Exception as e:
        return None, None, None, str(e)

def save_bytes_to_file(bytes_data, path):
    with open(path, "wb") as f:
        f.write(bytes_data)

def try_extract_from_zip_bytes(zip_bytes, extract_folder):
    try:
        ensure_dir(extract_folder)
        zip_path = os.path.join(extract_folder, "tmp_download.zip")
        save_bytes_to_file(zip_bytes, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_folder)

        collected_texts = []
        for root, _, files in os.walk(extract_folder):
            for fname in files:
                if fname.lower().endswith(('.html', '.htm', '.xml', '.txt', '.xhtml')):
                    try:
                        with open(os.path.join(root, fname), "r", encoding="utf-8", errors="ignore") as f:
                            html = f.read()
                            t = extract_text_from_html_string(html)
                            if t and len(t) > 10:
                                collected_texts.append(t)
                    except:
                        continue
        try:
            os.remove(zip_path)
            shutil.rmtree(extract_folder)
        except:
            pass

        return "\n".join(collected_texts)
    except Exception:
        return ""

def try_get_viewer_iframe_text(rcp_no):
    """공시번호(rcpNo)에 해당하는 본문 viewer.do 페이지만 텍스트 추출 (중복 제거 버전)"""
    base_url = f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcp_no}"
    try:
        res = requests.get(base_url, headers=HEADERS, timeout=TIMEOUT)
        soup = BeautifulSoup(res.text, "html.parser")

        # 본문에 해당하는 iframe(dcmNo) 하나만 추출
        iframe_tag = soup.select_one("iframe#iframeMain")
        if not iframe_tag:
            # iframe이 없으면 기존처럼 전체 텍스트 추출
            return extract_text_from_html_string(res.text)

        iframe_src = iframe_tag.get("src")
        if not iframe_src:
            return extract_text_from_html_string(res.text)

        iframe_url = urljoin(base_url, iframe_src)

        # 본문 iframe의 내용만 가져오기
        viewer_res = requests.get(iframe_url, headers=HEADERS, timeout=TIMEOUT)
        text = extract_text_from_html_string(viewer_res.text)

        # 중복 라인 제거 (혹시 몰라서)
        lines = list(dict.fromkeys(text.splitlines()))
        text = "\n".join(lines)

        return text.strip()

    except Exception as e:
        print(f"iframe 추출 실패: {e}")
        return ""

def extract_text_for_rcept(rcept_no):
    status_code, content_type, content, err = download_document_response(rcept_no)

    # 여러 경로에서 가져온 텍스트 중 중복 제거용
    text_sources = set()

    if err:
        iframe_text = try_get_viewer_iframe_text(rcept_no)
        if iframe_text:
            text_sources.add(iframe_text)
    else:
        if content and len(content) > 0:
            if 'zip' in (content_type or "").lower() or content[:4] == b'PK\x03\x04':
                fldr = os.path.join(SAVE_DIR, rcept_no)
                txt = try_extract_from_zip_bytes(content, fldr)
                if txt:
                    text_sources.add(txt)
            else:
                try:
                    dec = content.decode('utf-8', errors='ignore')
                    txt = extract_text_from_html_string(dec)
                    if txt:
                        text_sources.add(txt)
                except:
                    pass

    # iframe에서도 마지막으로 한 번 더 시도
    iframe_text = try_get_viewer_iframe_text(rcept_no)
    if iframe_text:
        text_sources.add(iframe_text)

    # 최종 합치기 + 줄 단위 중복 제거
    combined = "\n".join(text_sources)
    lines = list(dict.fromkeys(combined.splitlines()))
    combined = "\n".join(lines)

    return combined.strip()

def extract_keyword_contexts(text, keyword, window=2):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    matches = []
    seen = set()

    for i, sent in enumerate(sentences):
        if keyword in sent:
            start = max(0, i - window)
            end = min(len(sentences), i + window + 1)
            context = " ".join(sentences[start:end]).strip()

            # 동일 문맥 중복 방지
            if context not in seen:
                seen.add(context)
                matches.append(context)

    return matches

def search_keyword_in_reports():
    ensure_dir(SAVE_DIR)
    all_results = []
    total_checked = 0
    all_reports = []   # <-- 누락되어 있던 변수 정의 추가 (원본 의도대로 전체 수집 후 처리)

    # --- 페이지 단위로 목록 수집 ---
    page_no = 1
    while True:
        url = "https://opendart.fss.or.kr/api/list.json"
        params = {
            'crtfc_key': API_KEY,
            'corp_code': CORP_CODE,
            'bgn_de': START_DATE,
            'end_de': END_DATE,
            'page_no': page_no,
            'page_count': 100,
        }
        res = requests.get(url, params=params)
        data = res.json()
        page_data = data.get('list', [])

        if not page_data:
            break  # 공시 없으면 종료

        all_reports.extend(page_data)
        print(f"[{page_no}]페이지 수집 완료 ({len(page_data)}건)")

        # 100건보다 적으면 마지막 페이지
        if len(page_data) < 100:
            break
        page_no += 1

    print(f"\n📄 총 {len(all_reports)}건의 공시 수집 완료.\n")

    # --- 수집한 전체 목록을 순회하며 본문에서 키워드 문맥을 찾음 ---
    for report in tqdm(all_reports, desc="processing reports"):
        total_checked += 1
        rcp_no = report.get("rcept_no")
        report_nm = report.get("report_nm")
        rcept_dt = report.get("rcept_dt")

        text = extract_text_for_rcept(rcp_no)
        if not text:
            continue

        contexts = extract_keyword_contexts(text, KEYWORD, window=2)
        if contexts:
            print(f"\n✅ [{report_nm}] ({rcept_dt})")
            print(f"🔍 키워드 '{KEYWORD}' 총 {len(contexts)}회 발견\n")

            for idx, c in enumerate(contexts, start=1):
                preview = c[:400].replace('\n', ' ')
                print(f"{idx}. {preview}...\n")

            print("-" * 100)

            all_results.append({
                "공시명": report_nm,
                "일자": rcept_dt,
                "keyword": KEYWORD,
                "총_발견_횟수": len(contexts),
                "문맥": contexts,
                "url": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={report.get('rcept_no')}"
            })

        time.sleep(0.6)

    with open(SAVE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n총 {total_checked}건 중 {len(all_results)}건에서 키워드 발견 ✅")
    print(f"요약 결과 저장 완료 → {SAVE_JSON_PATH}")

if __name__ == "__main__":
    search_keyword_in_reports()