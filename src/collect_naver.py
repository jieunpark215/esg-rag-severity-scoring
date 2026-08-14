import os
import sys
import urllib.request
import urllib.parse
import datetime
import time
import json
import ssl, certifi  # HTTPS 인증서
import re

client_id = 'NAVER_CLIENT_ID'
client_secret = 'NAVER_CLIENT_SECRET'

# ===== 공통 유틸 =====
def getRequestUrl(url):
    req = urllib.request.Request(url)
    req.add_header("X-Naver-Client-Id", client_id)
    req.add_header("X-Naver-Client-Secret", client_secret)
    ctx = ssl.create_default_context(cafile=certifi.where())

    try:
        response = urllib.request.urlopen(req, context=ctx, timeout=20)
        if response.getcode() == 200:
            print("[%s] URL Request Success" % datetime.datetime.now())
            return response.read().decode("utf-8")
    except Exception as e:
        print(e)
        print("[%s] Error for URL : %s" % (datetime.datetime.now(), url))
        return None

def getNaverSearch(node, srcText, start, display):
    base = "https://openapi.naver.com/v1/search"
    node = "/%s.json" % node
    parameters = "?query=%s&start=%s&display=%s&sort=date" % (
        urllib.parse.quote(srcText),
        start,
        display,
    )
    url = base + node + parameters
    responseDecode = getRequestUrl(url)
    if responseDecode is None:
        return None
    else:
        return json.loads(responseDecode)

def getPostData(post, jsonResult, cnt):
    title = post["title"]
    description = post["description"]
    org_link = post["originallink"]
    link = post["link"]
    pDate = datetime.datetime.strptime(post["pubDate"], "%a, %d %b %Y %H:%M:%S %z")
    pDate = pDate.strftime("%Y-%m-%d %H:%M:%S")
    jsonResult.append(
        {
            "cnt": cnt,
            "title": title,
            "description": description,
            "org_link": org_link,
            "link": link,
            "pDate": pDate,
        }
    )

# ===== 새로 추가: 기간 파서 =====
def parse_yyMMdd_range(s: str):
    """
    'YYMMDD-YYMMDD' 형식을 받아 (start_dt, end_dt) 반환.
    YY는 2000~2099로 간주. (예: 250501 -> 2025-05-01)
    """
    pat = r"^\s*(\d{6})\s*-\s*(\d{6})\s*$"
    m = re.match(pat, s)
    if not m:
        raise ValueError("형식은 YYMMDD-YYMMDD 여야 합니다. 예: 250501-250707")

    def to_date(yyMMdd):
        yy = int(yyMMdd[:2])
        year = 2000 + yy  # 20YY로 해석
        month = int(yyMMdd[2:4])
        day = int(yyMMdd[4:6])
        return datetime.datetime(year, month, day)

    start_dt = to_date(m.group(1))
    end_dt = to_date(m.group(2))

    if end_dt < start_dt:
        raise ValueError("종료일이 시작일보다 빠릅니다.")
    # 종료일 포함
    end_dt = end_dt + datetime.timedelta(hours=23, minutes=59, seconds=59)
    return start_dt, end_dt

# ===== 메인 =====
def main():
    node = "news"  # 크롤링 대상

    base_query = "(포스코 | POSCO)"

    srcText = input("키워드를 입력하세요: ").strip()
    period_text = input("기간을 입력하세요(YYMMDD-YYMMDD, 비우면 250501-251101로 자동 설정): ").strip()

    full_query = f"{base_query} {srcText}".strip()
    print(f"\n[검색 쿼리] {full_query}")

    # (기간 설정)
    if period_text:
        try:
            start_dt, end_dt = parse_yyMMdd_range(period_text)
        except ValueError as e:
            print(f"❌ 기간 입력 오류: {e}")
            return
    else:
        # ✅ 기본값을 2025-05-01 ~ 2025-11-01로 고정
        start_dt = datetime.datetime(2025, 5, 1)
        end_dt = datetime.datetime(2025, 11, 1, 23, 59, 59)

    print(f"📅 수집 기간: {start_dt.strftime('%Y-%m-%d')} ~ {end_dt.strftime('%Y-%m-%d')}")

    cnt = 0
    jsonResult = []

    jsonResponse = getNaverSearch(node, full_query, 1, 100)
    if (jsonResponse is None) or ("items" not in jsonResponse):
        print("❌ API 호출 실패 또는 결과 없음")
        return

    total = jsonResponse.get("total", 0)
    print(f"전체 검색 예상 건수: {total}")

    while (jsonResponse is not None) and (jsonResponse.get("display", 0) != 0):
        for post in jsonResponse["items"]:
            pub_dt = datetime.datetime.strptime(post["pubDate"], "%a, %d %b %Y %H:%M:%S %z")
            pub_dt_naive = pub_dt.replace(tzinfo=None)
            if start_dt <= pub_dt_naive <= end_dt:
                cnt += 1
                getPostData(post, jsonResult, cnt)

        next_start = jsonResponse["start"] + jsonResponse["display"]
        if next_start > 1000:
            break
        jsonResponse = getNaverSearch(node, full_query, next_start, 100)

    safe_keyword = srcText.replace(" ", "_")
    if period_text:
        safe_period = period_text.replace(" ", "").replace("/", "").replace("\\", "")
    else:
        safe_period = "250501-251101"

    filename = f"posco_{safe_keyword}_naver_news_{safe_period}.json"

    with open(filename, "w", encoding="utf-8") as outfile:
        jsonFile = json.dumps(jsonResult, indent=4, sort_keys=True, ensure_ascii=False)
        outfile.write(jsonFile)

    print("\n===============================")
    print("입력한 기간 내 기사만 저장됨 ✅")
    print(f"가져온 데이터 : {cnt} 건")
    print(f"저장 파일명  : {filename}")
    print("===============================\n")

# 실행
if __name__ == "__main__":
    main()