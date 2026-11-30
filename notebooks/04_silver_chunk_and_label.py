# Databricks notebook source
# DBTITLE 1,自動偵測可用的 Claude Foundation Model Endpoint
import requests

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
HOST = ctx.apiUrl().get().rstrip("/")
TOKEN = ctx.apiToken().get()
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}

resp = requests.get(f"{HOST}/api/2.0/serving-endpoints", headers=HEADERS, timeout=30)
resp.raise_for_status()

# 取得所有 endpoint 名稱與 model
endpoints = resp.json().get("endpoints", [])
model_priority = [
    "databricks-llama-4-maverick",
    "anthropic/claude-3-sonnet-20240229",
    "anthropic/claude-3-haiku-20240307",
]
endpoint_models = []
for ep in endpoints:
    name = ep["name"]
    model = ep.get("model_name") or ep.get("model") or ""
    endpoint_models.append((name, model))
# 依 model_priority 排序，未列舉的排最後
endpoint_models_sorted = sorted(
    endpoint_models,
    key=lambda x: [model_priority.index(x[1]) if x[1] in model_priority else len(model_priority), x[0]],
)
print("可用 Databricks Serving Endpoints （由高階到低階）:")
for name, model in endpoint_models_sorted:
    print(f" - {name} ({model})")

# 相容 cell 2 的模型選擇：此 workspace 目前無 Claude，此清單為空，cell 2 會 fallback 到最強可用模型
claude_endpoints = [name for name, model in endpoint_models_sorted if "claude" in f"{name} {model}".lower()]

# COMMAND ----------

# DBTITLE 1,設定參數與讀取 lesson_metadata
from pathlib import Path
from pyspark.sql import functions as F

# === 參數設定 ===
TRANSCRIPT_DIR = Path("/Volumes/workspace/piano_rag/processed_transcripts")
METADATA_TABLE = "workspace.piano_rag.lesson_metadata"
SILVER_TABLE = "workspace.piano_rag.silver_lesson_chunks"
PROMPT_VERSION = "silver_label_v1.0"

# 先試跑第 83、87 堂；驗證沒問題後改成 None 跑全部 10 堂
TARGET_LESSONS = None  # 全部 10 堂

# 自動選擇最新的 Sonnet endpoint（也可手動指定字串）；此 workspace 目前無 Claude，改用最強可用模型
sonnet_eps = sorted([e for e in claude_endpoints if "sonnet" in e.lower()])
if sonnet_eps:
    CLAUDE_ENDPOINT = sonnet_eps[-1]
elif claude_endpoints:
    CLAUDE_ENDPOINT = claude_endpoints[0]
else:
    CLAUDE_ENDPOINT = "databricks-llama-4-maverick"
print(f"本次使用模型 Endpoint: {CLAUDE_ENDPOINT}")

# 讀取 metadata 並轉成依 lesson_no 索引的字典
meta_rows = spark.table(METADATA_TABLE).collect()
LESSON_META = {}
for r in meta_rows:
    LESSON_META.setdefault(r["堂數"], []).append({
        "lesson_date": r["上課日期"].isoformat() if r["上課日期"] else None,
        "piece_label": r["曲目"],
        "book_source": r["書本來源"],
        "piece_name": r["曲目"],
        "composer": r["作曲者/作者"],
    })

print(f"已載入 metadata 堂數: {sorted(LESSON_META.keys())}")

# COMMAND ----------

# DBTITLE 1,雙版面解析器（相容第 83 堂 ### 標題 & 第 87 堂內嵌標題）＋規則異常偵測
import re
from datetime import datetime

FILE_RE = re.compile(r"^(?P<date>\d{8})_鋼琴(?P<lesson_no>\d+)_雅婷_gemini_argon_corrected\.txt$")
HEADING_RE = re.compile(r"^#{1,4}\s+(.+?)\s*$")
SUMMARY_HEADING_RE = re.compile(r"(總結|練習重點|指定曲目|課後作業|重點整理|本堂重點|複習重點)")
# 支援 **[MM:SS]**、**[HH:MM:SS]**、[MM:SS]–[MM:SS]，允許前方有條列符號或標題符號
TS_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*|#{1,4}\s*)?(?:\*\*)?\[(\d{1,2}:\d{2}(?::\d{2})?)\]"
    r"(?:\s*[-–~]\s*\[?\d{1,2}:\d{2}(?::\d{2})?\]?)?(?:\*\*)?[:：]?\s*(.*)$"
)

def normalize_ts(ts: str) -> str:
    """統一轉成 HH:MM:SS，確保字串排序等於時間排序"""
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    else:
        h, m, s = parts[0], parts[1], parts[2]
    return f"{h:02d}:{m:02d}:{s:02d}"

def has_repetition_anomaly(text: str, min_phrase_len: int = 8, repeat_threshold: int = 4) -> bool:
    """中文字元級重複幻覺偵測（不依賴空白分詞）"""
    compact = re.sub(r"\s+", "", text)
    if len(compact) < min_phrase_len * repeat_threshold:
        return False
    return bool(re.search(rf"(.{{{min_phrase_len},30}}?)\1{{{repeat_threshold - 1},}}", compact))

def parse_argon_transcript(file_path: Path) -> list[dict]:
    m = FILE_RE.match(file_path.name)
    if not m:
        return []

    file_date_str = datetime.strptime(m.group("date"), "%Y%m%d").date().isoformat()
    lesson_no = int(m.group("lesson_no"))
    lines = file_path.read_text(encoding="utf-8").splitlines()

    # 預先標記哪些行含有時間戳，用來準確判斷文末 summary 區塊（避免誤切開頭標題）
    ts_line_indices = [i for i, ln in enumerate(lines) if TS_LINE_RE.match(ln)]
    last_ts_idx = ts_line_indices[-1] if ts_line_indices else -1

    chunks = []
    current_h3 = None
    in_summary = False
    summary_lines = []
    cur_chunk = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if in_summary:
                summary_lines.append("")
            elif cur_chunk is not None:
                cur_chunk["body_lines"].append("")
            continue

        # 檢查是否進入文末總結區（標題命中關鍵字，且該行之後不再出現時間戳）
        h_match = HEADING_RE.match(stripped)
        if h_match and SUMMARY_HEADING_RE.search(h_match.group(1)) and idx > last_ts_idx:
            in_summary = True
            summary_lines.append(stripped)
            continue

        if in_summary:
            summary_lines.append(stripped)
            continue

        # 檢查是否為時間戳行（優先於一般標題，避免 ### **[00:12]** 被當純標題）
        ts_match = TS_LINE_RE.match(stripped)
        if ts_match:
            if cur_chunk is not None:
                chunks.append(cur_chunk)
            ts_norm = normalize_ts(ts_match.group(1))
            rest = ts_match.group(2).strip()
            # 抽離同行的粗體小標作為 section_title（相容第 87 課版面）
            inline_title_m = re.match(r"^(?:\*\*)?([^。！？\n]{2,40})(?:\*\*)?(?:[:：]|\s|$)", rest)
            inline_title = inline_title_m.group(1).strip("* ：:") if inline_title_m else None
            section_title = " / ".join(
                [x for x in [current_h3, inline_title] if x and x != "【課堂精華逐字稿】"]
            ) or current_h3

            cur_chunk = {
                "lesson_no": lesson_no,
                "filename_date": file_date_str,
                "source_file": file_path.name,
                "chunk_type": "transcript",
                "timestamp_start": ts_norm,
                "section_title": section_title,
                "body_lines": [rest] if rest else [],
            }
            continue

        if h_match:
            heading_text = h_match.group(1).strip("* ")
            # 過濾掉頂層通用標題
            if "課堂精華" not in heading_text and "逐字稿" not in heading_text:
                current_h3 = heading_text
            continue

        if cur_chunk is not None:
            cur_chunk["body_lines"].append(stripped)

    if cur_chunk is not None:
        chunks.append(cur_chunk)

    # 整理 transcript chunks 並回填 timestamp_end
    results = []
    for seq, c in enumerate(chunks, start=1):
        raw_text = "\n".join(c["body_lines"]).strip()
        ts_end = chunks[seq]["timestamp_start"] if seq < len(chunks) else None
        dq_flags = []
        if len(raw_text) < 40:
            dq_flags.append("short_chunk")
        if len(raw_text) > 2500:
            dq_flags.append("long_chunk")
        if has_repetition_anomaly(raw_text):
            dq_flags.append("repetition_anomaly")

        results.append({
            "chunk_id": f"L{lesson_no:03d}_transcript_{seq:03d}",
            "seq": seq,
            "lesson_no": lesson_no,
            "filename_date": file_date_str,
            "source_file": c["source_file"],
            "chunk_type": "transcript",
            "timestamp_start": c["timestamp_start"],
            "timestamp_end": ts_end,
            "section_title": c["section_title"],
            "raw_text": raw_text,
            "char_count": len(raw_text),
            "dq_flags": dq_flags,
        })

    # 獨立加入文末 summary chunk
    summary_text = "\n".join(summary_lines).strip()
    if summary_text:
        results.append({
            "chunk_id": f"L{lesson_no:03d}_summary_001",
            "seq": 0,
            "lesson_no": lesson_no,
            "filename_date": file_date_str,
            "source_file": file_path.name,
            "chunk_type": "summary",
            "timestamp_start": None,
            "timestamp_end": None,
            "section_title": "課堂練習重點與指定曲目總結",
            "raw_text": summary_text,
            "char_count": len(summary_text),
            "dq_flags": ["short_chunk"] if len(summary_text) < 40 else [],
        })

    return results

# 快速驗證解析結果（還沒花任何 LLM token）
argon_files = sorted(TRANSCRIPT_DIR.glob("*_雅婷_gemini_argon_corrected.txt"))
parsed_by_lesson = {}
for fp in argon_files:
    m = FILE_RE.match(fp.name)
    if not m:
        continue
    lno = int(m.group("lesson_no"))
    if TARGET_LESSONS and lno not in TARGET_LESSONS:
        continue
    parsed = parse_argon_transcript(fp)
    parsed_by_lesson[lno] = parsed
    t_cnt = sum(1 for x in parsed if x["chunk_type"] == "transcript")
    s_cnt = sum(1 for x in parsed if x["chunk_type"] == "summary")
    print(f"第 {lno} 堂 ({fp.name}) -> transcript: {t_cnt} 塊, summary: {s_cnt} 塊")

# COMMAND ----------

# DBTITLE 1,呼叫 Databricks Claude 進行結構化曲目標註與異常攔截
import json
import time

SYSTEM_PROMPT = """你是一位嚴謹的鋼琴課資料標註工程師。
你的任務是根據「該堂課的官方曲目候選清單 (candidates)」，為整堂課依時間順序排列的逐字稿段落標註對應曲目與類型，並抓出逐字稿與官方清單矛盾的異常。

嚴格規則：
1. matched_piece 必須**逐字完全等於** candidates 陣列中的某一個字串，或是固定值 "general_or_technique"。絕不可自行發明、縮寫或修改字串。
2. 若段落內容屬於音樂史閒聊、基本功（音階、琶音、暖手、手型講解）、或行政排課，請標為 matched_piece = "general_or_technique"，不要硬塞到某首曲子。
3. 善用上下文連續性：若前一段在教某首曲子，下一段老師接著講「再來一次」「左手太重」，應延續同一首曲子。
4. 異常偵測 (needs_review)：若逐字稿明確提到某首曲號或曲名，但該曲目**不在** candidates 中（例如清單只列徹爾尼 No.1 與 No.6，逐字稿卻說練習曲第五首），請先選最相近的 candidate（或 "general_or_technique"），並務必將 needs_review 設為 true，在 review_reason 用一句繁體中文說明矛盾點（如「逐字稿提及練習曲第五首，與 CSV 候選 No.1/No.6 不符，疑為 STT 誤聽或表單筆誤」）。
5. segment_type 必須從以下枚舉擇一：
   - "piece_instruction" (特定曲目指導)
   - "technique_warmup" (基本功/音階/指法熱身)
   - "music_history" (音樂史/背景/欣賞)
   - "admin_chat" (排課/閒聊/雜項)
6. 只輸出合法 JSON，不要任何額外解說。格式如下：
{
  "labels": [
    {
      "seq": 1,
      "matched_piece": "<exact candidate string or general_or_technique>",
      "segment_type": "piece_instruction",
      "needs_review": false,
      "review_reason": null
    }
  ]
}
"""

def extract_json_object(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"無法從模型輸出解析 JSON:\n{text[:500]}")
    return json.loads(cleaned[start:end + 1])

def call_databricks_claude(lesson_no: int, transcript_chunks: list[dict], candidates: list[str], max_retries: int = 3) -> dict[int, dict]:
    payload_chunks = [
        {
            "seq": c["seq"],
            "timestamp_start": c["timestamp_start"],
            "section_title": c["section_title"],
            "text": c["raw_text"],
        }
        for c in transcript_chunks
    ]
    user_content = json.dumps(
        {
            "lesson_no": lesson_no,
            "candidates": candidates,
            "chunks": payload_chunks,
        },
        ensure_ascii=False,
        indent=2,
    )

    body = {
        "model": CLAUDE_ENDPOINT,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
    }

    for attempt in range(1, max_retries + 1):
        resp = requests.post(
            f"{HOST}/serving-endpoints/chat/completions",
            headers=HEADERS,
            json=body,
            timeout=180,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            return {int(item["seq"]): item for item in parsed["labels"]}
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
            wait = 2 ** attempt
            print(f"第 {lesson_no} 堂遇到 HTTP {resp.status_code}，{wait}s 後重試...")
            time.sleep(wait)
            continue
        raise RuntimeError(f"Databricks API 失敗 ({resp.status_code}): {resp.text[:500]}")

# 執行標註並組裝 Silver 列
silver_records = []
VALID_SEGMENT_TYPES = {"piece_instruction", "technique_warmup", "music_history", "admin_chat", "lesson_summary"}

for lesson_no, chunks in sorted(parsed_by_lesson.items()):
    meta_list = LESSON_META.get(lesson_no, [])
    assert meta_list, f"lesson_metadata 缺少第 {lesson_no} 堂資料！"

    lesson_date = meta_list[0]["lesson_date"]
    candidate_map = {m["piece_label"]: m for m in meta_list}
    candidates = list(candidate_map.keys())
    allowed_values = set(candidates) | {"general_or_technique"}

    transcript_chunks = [c for c in chunks if c["chunk_type"] == "transcript"]
    t0 = time.time()
    label_map = call_databricks_claude(lesson_no, transcript_chunks, candidates)
    print(f"第 {lesson_no} 堂標註完成 ({len(transcript_chunks)} 塊, 耗時 {time.time() - t0:.1f}s)")

    for c in chunks:
        filename_date_mismatch = (c["filename_date"] != lesson_date)
        dq_flags = list(c["dq_flags"])

        if c["chunk_type"] == "summary":
            matched_piece = "lesson_summary"
            book_source = None
            composer = None
            segment_type = "lesson_summary"
            needs_review = False
            review_reason = None
            ts_label = "課堂總結"
        else:
            lbl = label_map.get(c["seq"])
            if not lbl:
                dq_flags.append("missing_llm_label")
                matched_piece = "general_or_technique"
                segment_type = "admin_chat"
                needs_review = True
                review_reason = "LLM 漏回此段落標註，需人工確認"
            else:
                matched_piece = lbl.get("matched_piece", "general_or_technique")
                segment_type = lbl.get("segment_type", "admin_chat")
                needs_review = bool(lbl.get("needs_review", False))
                review_reason = lbl.get("review_reason")

                # 受控值強制檢查（防幻覺關卡）
                if matched_piece not in allowed_values:
                    dq_flags.append(f"invalid_piece_fallback:{matched_piece}")
                    review_reason = f"模型輸出未在候選清單之值 ({matched_piece})；原理由: {review_reason}"
                    matched_piece = "general_or_technique"
                    needs_review = True

                if segment_type not in VALID_SEGMENT_TYPES:
                    dq_flags.append(f"invalid_segment_type:{segment_type}")
                    segment_type = "admin_chat"

            meta_hit = candidate_map.get(matched_piece)
            book_source = meta_hit["book_source"] if meta_hit else None
            composer = meta_hit["composer"] if meta_hit else None
            ts_label = f"{c['timestamp_start']}~{c['timestamp_end'] or 'end'}"

        embedding_text = (
            f"[第{lesson_no}堂 | {lesson_date} | {matched_piece} | {ts_label}] "
            f"{c['raw_text']}"
        )

        silver_records.append({
            "chunk_id": c["chunk_id"],
            "lesson_no": lesson_no,
            "lesson_date": lesson_date,
            "filename_date_mismatch": filename_date_mismatch,
            "source_file": c["source_file"],
            "source_model": "gemini-4-argon",
            "prompt_version": PROMPT_VERSION,
            "chunk_type": c["chunk_type"],
            "timestamp_start": c["timestamp_start"],
            "timestamp_end": c["timestamp_end"],
            "section_title": c["section_title"],
            "raw_text": c["raw_text"],
            "embedding_text": embedding_text,
            "matched_piece": matched_piece,
            "book_source": book_source,
            "composer": composer,
            "segment_type": segment_type,
            "needs_review": needs_review,
            "review_reason": review_reason,
            "char_count": c["char_count"],
            "dq_flags": dq_flags,
        })

# COMMAND ----------

# DBTITLE 1,人工覆核修正（L083 兩筆）
# === 人工覆核修正（2026-11-24，使用者確認） ===
# L083_transcript_001: 開場「我們來看徹爾尼」即為徹爾尼 No. 7 的開頭 → No. 7
# L083_transcript_024: 講的是未來想練的蕭邦六度音練習曲，非本堂實際教的曲子 → general_or_technique
MANUAL_OVERRIDES = {
    "L083_transcript_001": "No. 7",
    "L083_transcript_024": "general_or_technique",
    # 第 78 堂：逐字稿的「Op. 55 No. 1」實為候選清單的 Nocturne No. 4（STT 誤聽）
    "L078_transcript_008": "Nocturne No. 4 in F, Op 15 No 1 BI 55 5.",
    "L078_transcript_009": "Nocturne No. 4 in F, Op 15 No 1 BI 55 5.",
    "L078_transcript_010": "Nocturne No. 4 in F, Op 15 No 1 BI 55 5.",
    # 第 82 堂：004-008 為徹爾尼 No. 6（表單原漏列），009-012 才是新進度 No. 7
    "L082_transcript_004": "No. 6",
    "L082_transcript_005": "No. 6",
    "L082_transcript_006": "No. 6",
    "L082_transcript_007": "No. 6",
    "L082_transcript_008": "No. 6",
    # 第 85 堂：STT 把語助詞「吧」誤聽成 8，實為 No. 7
    "L085_transcript_004": "No. 7",
    "L085_transcript_005": "No. 7",
    "L085_transcript_006": "No. 7",
    "L085_transcript_007": "No. 7",
}
for r in silver_records:
    if r["chunk_id"] in MANUAL_OVERRIDES:
        r["matched_piece"] = MANUAL_OVERRIDES[r["chunk_id"]]
        r["needs_review"] = False
        r["review_reason"] = None
        meta_hit = next((m for m in LESSON_META[r["lesson_no"]] if m["piece_label"] == r["matched_piece"]), None)
        r["book_source"] = meta_hit["book_source"] if meta_hit else None
        r["composer"] = meta_hit["composer"] if meta_hit else None
        ts_label = f"{r['timestamp_start']}~{r['timestamp_end'] or 'end'}" if r["chunk_type"] == "transcript" else "課堂總結"
        r["embedding_text"] = f"[第{r['lesson_no']}堂 | {r['lesson_date']} | {r['matched_piece']} | {ts_label}] {r['raw_text']}"
        print(f"已修正 {r['chunk_id']} -> {r['matched_piece']}")

# === 清除已解決的假警報 needs_review ===
# L087_012-014: metadata 已修正（No.6→No.5），矛盾已由資料修正解決
# L083_002-014: No. 7 本身就在候選清單且內容確為該曲教學，flag 為模型誤報
# 另外無原因（review_reason=None）的 needs_review 屬畸形輸出，一律清除
CLEARED_REVIEW = {
    "L087_transcript_012", "L087_transcript_013", "L087_transcript_014",
    "L083_transcript_002",
    # 2026-11-24 全量人工覆核確認標註正確（清除假警報）
    "L078_transcript_005", "L078_transcript_006", "L078_transcript_007",
    "L078_transcript_013", "L078_transcript_014", "L078_transcript_015",
    "L080_transcript_016",
    *[f"L081_transcript_{i:03d}" for i in range(2, 14)],
    "L082_transcript_013", "L082_transcript_014", "L082_transcript_015", "L082_transcript_016",
}
for r in silver_records:
    if r["chunk_id"] in CLEARED_REVIEW or (r["needs_review"] and not r["review_reason"]):
        r["needs_review"] = False
        r["review_reason"] = None

# COMMAND ----------

# DBTITLE 1,Silver DQ Assertions（資料品質關卡）＋異常報表
from collections import defaultdict

print("========== SILVER DATA QUALITY REPORT ==========")
total_rows = len(silver_records)
chunk_ids = [r["chunk_id"] for r in silver_records]

# 1. 主鍵唯一性檢查
assert total_rows > 0, "Silver 資料為空！"
assert len(chunk_ids) == len(set(chunk_ids)), "發現重複 chunk_id！"

# 2. 時間戳單調遞增檢查 + 受控值檢查
by_lesson = defaultdict(list)
for r in silver_records:
    by_lesson[r["lesson_no"]].append(r)

ts_errors = []
vocab_errors = []
for lno, rows in sorted(by_lesson.items()):
    t_rows = [r for r in rows if r["chunk_type"] == "transcript"]
    s_rows = [r for r in rows if r["chunk_type"] == "summary"]
    allowed = {m["piece_label"] for m in LESSON_META[lno]} | {"general_or_technique", "lesson_summary"}

    for i in range(1, len(t_rows)):
        if t_rows[i]["timestamp_start"] < t_rows[i - 1]["timestamp_start"]:
            ts_errors.append((lno, t_rows[i]["chunk_id"], t_rows[i - 1]["timestamp_start"], t_rows[i]["timestamp_start"]))
            t_rows[i]["dq_flags"].append("timestamp_order_error")

    for r in rows:
        if r["matched_piece"] not in allowed:
            vocab_errors.append((r["chunk_id"], r["matched_piece"]))

    date_warn = " ⚠️ [檔名與Metadata日期不符]" if any(r["filename_date_mismatch"] for r in rows) else ""
    rev_cnt = sum(1 for r in rows if r["needs_review"])
    print(f"第 {lno} 堂 | transcript={len(t_rows):2d}, summary={len(s_rows)}, needs_review={rev_cnt}{date_warn}")

assert len(vocab_errors) == 0, f"受控值驗證失敗: {vocab_errors}"
print(f"\n[PASS] 主鍵唯一性 100% ({total_rows} chunks)")
print(f"[PASS] 受控曲目防幻覺檢查 100%")
print(f"[{'PASS' if not ts_errors else 'WARN'}] 時間戳遞增異常數: {len(ts_errors)}")

# 3. 列出所有觸發 needs_review 的段落供人工快速覆核
review_rows = [r for r in silver_records if r["needs_review"]]
print(f"\n需人工覆核段落 (needs_review=True): {len(review_rows)} / {total_rows} ({len(review_rows)/total_rows:.1%})")
for r in review_rows:
    print(f" - {r['chunk_id']} [{r['timestamp_start']}] -> {r['matched_piece']} | 原因: {r['review_reason']}")

# COMMAND ----------

# DBTITLE 1,寫入 Delta Table（開啟 CDF 供 Vector Search 用）＋本地匯出備份
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, BooleanType, ArrayType
)

SILVER_SCHEMA = StructType([
    StructField("chunk_id", StringType(), False),
    StructField("lesson_no", IntegerType(), False),
    StructField("lesson_date", StringType(), True),
    StructField("filename_date_mismatch", BooleanType(), False),
    StructField("source_file", StringType(), False),
    StructField("source_model", StringType(), False),
    StructField("prompt_version", StringType(), False),
    StructField("chunk_type", StringType(), False),
    StructField("timestamp_start", StringType(), True),
    StructField("timestamp_end", StringType(), True),
    StructField("section_title", StringType(), True),
    StructField("raw_text", StringType(), False),
    StructField("embedding_text", StringType(), False),
    StructField("matched_piece", StringType(), False),
    StructField("book_source", StringType(), True),
    StructField("composer", StringType(), True),
    StructField("segment_type", StringType(), False),
    StructField("needs_review", BooleanType(), False),
    StructField("review_reason", StringType(), True),
    StructField("char_count", IntegerType(), False),
    StructField("dq_flags", ArrayType(StringType()), False),
])

silver_df = (
    spark.createDataFrame(silver_records, schema=SILVER_SCHEMA)
    .withColumn("lesson_date", F.to_date("lesson_date"))
    .withColumn("updated_at", F.current_timestamp())
)

# 試跑 [83, 87] 時先只預覽，正式全量 (TARGET_LESSONS is None) 再寫正式表
if TARGET_LESSONS is None:
    (
        silver_df.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(SILVER_TABLE)
    )
    spark.sql(f"ALTER TABLE {SILVER_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    print(f"✅ 已寫入 {SILVER_TABLE} 並開啟 Change Data Feed！")

    # 順手匯出備份檔到 Volume，方便 11/26 到期前下載到本地 GitHub（現有 volume，無需建目錄）
    export_dir = Path("/Volumes/workspace/piano_rag/processed_transcripts")
    with open(export_dir / "silver_lesson_chunks.jsonl", "w", encoding="utf-8") as f:
        for r in silver_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ 已備份 JSONL 至 {export_dir / 'silver_lesson_chunks.jsonl'}")
else:
    print(f"ℹ️ 目前為試跑模式 (TARGET_LESSONS={TARGET_LESSONS})，未覆寫正式表；確認無誤後請將 Cell 2 改為 TARGET_LESSONS = None。")

display(
    silver_df.select(
        "chunk_id", "lesson_no", "timestamp_start", "matched_piece",
        "segment_type", "needs_review", "review_reason", "dq_flags"
    )
)