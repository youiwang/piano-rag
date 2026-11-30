# Databricks notebook source
# DBTITLE 1,補上 Primary Key 約束＋自動偵測 Embedding／生成／裁判 Endpoint
import json
import re
import time
import requests
from pathlib import Path

# 1. 補上 Delta Sync Index 必要的 PRIMARY KEY 約束
spark.sql("ALTER TABLE workspace.piano_rag.silver_lesson_chunks ALTER COLUMN chunk_id SET NOT NULL")
try:
    spark.sql("""
        ALTER TABLE workspace.piano_rag.silver_lesson_chunks
        ADD CONSTRAINT pk_silver_lesson_chunks PRIMARY KEY (chunk_id)
    """)
    print("✅ 已建立 PRIMARY KEY 約束")
except Exception as e:
    if "already exists" in str(e).lower():
        print("ℹ️ PRIMARY KEY 約束已存在，跳過")
    else:
        raise

# 2. 取得 Databricks 連線資訊
ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
HOST = ctx.apiUrl().get().rstrip("/")
TOKEN = ctx.apiToken().get()
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}

# 3. 列出所有 Serving Endpoints，確認 Vector Search 可用的 Embedding 端點名稱
ep_resp = requests.get(f"{HOST}/api/2.0/serving-endpoints", headers=HEADERS, timeout=30)
ep_resp.raise_for_status()
all_eps = sorted([ep["name"] for ep in ep_resp.json().get("endpoints", [])])
print(f"\n偵測到 {len(all_eps)} 個 Serving Endpoints:")
for name in all_eps:
    print(" -", name)

# 自動挑出模型名稱（若自動對應不符，請直接手動覆寫這四個變數）
def pick_endpoint(keywords, fallback):
    for ep in all_eps:
        low = ep.lower()
        if all(k in low for k in keywords):
            return ep
    return fallback

EMB_QWEN_EP = pick_endpoint(["qwen3", "embed"], "databricks-qwen3-embedding-0-6b")
EMB_GTE_EP  = pick_endpoint(["gte", "large"],   "databricks-gte-large-en")
GEN_MODEL   = pick_endpoint(["qwen35", "122b"], "system.ai.qwen35-122b-a10b")
JUDGE_MODEL = pick_endpoint(["gpt", "oss", "120b"], "system.ai.gpt-oss-120b")

# 自動偵測可用的 Chat Completions 路由（AI Gateway vs Legacy Serving）
CHAT_URLS = [
    f"{HOST}/ai-gateway/mlflow/v1/chat/completions",
    f"{HOST}/serving-endpoints/chat/completions",
]
ACTIVE_CHAT_URL = None
for url in CHAT_URLS:
    r = requests.post(
        url, headers=HEADERS,
        json={"model": GEN_MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
        timeout=30,
    )
    if r.status_code == 200:
        ACTIVE_CHAT_URL = url
        break
    print(f"測試路由 {url} 回傳 {r.status_code}: {r.text[:150]}")

assert ACTIVE_CHAT_URL, "找不到可用的 Chat Completions 路由，請檢查 GEN_MODEL 名稱（可對照上方清單修正）"
print("\n=== 本次實驗模型配置 ===")
print(f"Chat URL      : {ACTIVE_CHAT_URL}")
print(f"Embedding 主線 : {EMB_QWEN_EP}")
print(f"Embedding 對照 : {EMB_GTE_EP}")
print(f"RAG 生成模型   : {GEN_MODEL}")
print(f"LLM 裁判模型   : {JUDGE_MODEL}")

# COMMAND ----------

# DBTITLE 1,建立 Mosaic AI Vector Search Endpoint（約等 5–10 分鐘）
VS_ENDPOINT_NAME = "piano_rag_vs_endpoint"

def ensure_vs_endpoint(name: str):
    url = f"{HOST}/api/2.0/vector-search/endpoints/{name}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code == 404:
        print(f"建立 Vector Search Endpoint: {name} ...")
        cr = requests.post(
            f"{HOST}/api/2.0/vector-search/endpoints",
            headers=HEADERS,
            json={"name": name, "endpoint_type": "STANDARD"},
            timeout=30,
        )
        cr.raise_for_status()
    else:
        r.raise_for_status()
        print(f"Endpoint {name} 已存在，檢查狀態...")

    while True:
        st = requests.get(url, headers=HEADERS, timeout=30).json()
        state = st.get("endpoint_status", {}).get("state", "UNKNOWN")
        print(f"  [{time.strftime('%H:%M:%S')}] Endpoint 狀態: {state}")
        if state == "ONLINE":
            print("✅ Vector Search Endpoint 已上線！")
            return
        if state in ("OFFLINE", "PROVISIONING_FAILED"):
            raise RuntimeError(f"Endpoint 建立失敗: {st}")
        time.sleep(20)

ensure_vs_endpoint(VS_ENDPOINT_NAME)

# COMMAND ----------

# DBTITLE 1,建立兩個 Delta Sync Index（qwen3 中文主線 vs gte 英文對照組）
SOURCE_TABLE = "workspace.piano_rag.silver_lesson_chunks"
INDEX_QWEN = "workspace.piano_rag.silver_chunks_idx_qwen3"
INDEX_GTE  = "workspace.piano_rag.silver_chunks_idx_gte"

def ensure_delta_sync_index(index_name: str, embedding_endpoint: str):
    url = f"{HOST}/api/2.0/vector-search/indexes/{index_name}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code == 404:
        print(f"建立 Delta Sync Index: {index_name} (embedding={embedding_endpoint}) ...")
        payload = {
            "name": index_name,
            "endpoint_name": VS_ENDPOINT_NAME,
            "primary_key": "chunk_id",
            "index_type": "DELTA_SYNC",
            "delta_sync_index_spec": {
                "source_table": SOURCE_TABLE,
                "pipeline_type": "TRIGGERED",
                "embedding_source_columns": [
                    {
                        "name": "embedding_text",
                        "embedding_model_endpoint_name": embedding_endpoint,
                    }
                ],
            },
        }
        cr = requests.post(f"{HOST}/api/2.0/vector-search/indexes", headers=HEADERS, json=payload, timeout=60)
        if cr.status_code >= 400:
            raise RuntimeError(f"建立 Index 失敗 ({cr.status_code}): {cr.text}")
    else:
        r.raise_for_status()
        print(f"Index {index_name} 已存在，檢查同步狀態...")

    while True:
        info = requests.get(url, headers=HEADERS, timeout=30).json()
        status = info.get("status", {})
        ready = status.get("ready", False)
        msg = status.get("message", "")
        detailed = status.get("detailed_state", "")
        print(f"  [{time.strftime('%H:%M:%S')}] {index_name} | ready={ready} | {detailed}")
        if ready:
            print(f"✅ Index {index_name} 已就緒！")
            return
        if "FAIL" in detailed.upper():
            raise RuntimeError(f"Index 同步失敗: {status}")
        time.sleep(15)

ensure_delta_sync_index(INDEX_QWEN, EMB_QWEN_EP)
ensure_delta_sync_index(INDEX_GTE,  EMB_GTE_EP)

# COMMAND ----------

# DBTITLE 1,自動草擬 golden_rag_v1.jsonl（免重聽音檔，產出後請花 15 分鐘人工審核微調）
GOLDEN_DIR = "/Volumes/workspace/piano_rag/golden"
dbutils.fs.mkdirs(GOLDEN_DIR)
GOLDEN_PATH = GOLDEN_DIR + "/golden_rag_v1.jsonl"

def normalize_message_content(content) -> str:
    """相容 Databricks AI Gateway 回傳純字串或 reasoning/text 區塊 list"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in ("reasoning", "thinking"):
                    continue
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content)

def call_chat(model: str, system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 2048):
    t0 = time.time()
    r = requests.post(
        ACTIVE_CHAT_URL,
        headers=HEADERS,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=180,
    )
    r.raise_for_status()
    data = r.json()
    raw_content = data["choices"][0]["message"].get("content", "")
    content = normalize_message_content(raw_content)
    usage = data.get("usage", {})
    return content, time.time() - t0, usage

def clean_llm_text(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json|jsonl)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned

def extract_json(text: str):
    """給 Cell 6 單一物件 JSON 解析用（改用 raw_decode，避免貪婪匹配吃進尾部雜訊）"""
    cleaned = clean_llm_text(text)
    decoder = json.JSONDecoder()
    start_candidates = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if not start_candidates:
        raise ValueError(f"找不到 JSON 起始符號:\n{cleaned[:400]}")
    start = min(start_candidates)
    obj, _ = decoder.raw_decode(cleaned[start:])
    return obj

def parse_golden_items(text: str) -> list[dict]:
    """容錯解析 JSON 陣列或 JSONL，單題出錯不會拖垮整批"""
    cleaned = clean_llm_text(text)
    # 1. 先嘗試整體解析（若模型回傳標準 JSON 陣列）
    try:
        parsed = extract_json(cleaned)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            return parsed["items"]
    except Exception:
        pass

    # 2. 改採逐行 JSONL 解析
    items = []
    skipped = 0
    for ln in cleaned.splitlines():
        ln = ln.strip().rstrip(",")
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict) and "id" in obj and "inputs" in obj:
                items.append(obj)
        except json.JSONDecodeError:
            skipped += 1

    # 3. 若模型有換行縮排導致逐行失敗，用 raw_decode 掃描救出每個完整物件
    if not items:
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(cleaned):
            pos = cleaned.find('{"id"', idx)
            if pos == -1:
                pos = cleaned.find("{\n", idx)
            if pos == -1:
                break
            try:
                obj, end_offset = decoder.raw_decode(cleaned[pos:])
                if isinstance(obj, dict) and "id" in obj and "inputs" in obj:
                    items.append(obj)
                idx = pos + end_offset
            except json.JSONDecodeError:
                skipped += 1
                idx = pos + 1

    if skipped:
        print(f"⚠️ 略過 {skipped} 筆格式異常題目，成功救回 {len(items)} 題")
    if not items:
        raise ValueError(f"無法解析任何題目，模型前 500 字如下:\n{cleaned[:500]}")
    return items

def file_exists(path):
    try:
        dbutils.fs.head(path, 1)
        return True
    except Exception:
        return False

if not file_exists(GOLDEN_PATH):
    sample_rows = (
        spark.table(SOURCE_TABLE)
        .filter("chunk_type = 'transcript' AND char_count >= 180 AND needs_review = false")
        .select("chunk_id", "lesson_no", "lesson_date", "timestamp_start", "matched_piece", "raw_text")
        .orderBy("lesson_no", "timestamp_start")
        .collect()
    )
    step = max(1, len(sample_rows) // 30)
    picked = sample_rows[::step][:30]
    context_items = [
        {
            "chunk_id": r["chunk_id"],
            "lesson_no": r["lesson_no"],
            "lesson_date": str(r["lesson_date"]),
            "timestamp_start": r["timestamp_start"],
            "matched_piece": r["matched_piece"],
            "text": r["raw_text"][:600],
        }
        for r in picked
    ]

    draft_sys = """你是 RAG 評測工程師。請根據提供的鋼琴課 Silver chunks，設計 18 題繁體中文 Golden Dataset 測試題初稿，嚴格遵守以下配比：
- single_lesson (單堂直接問答): 5 題
- cross_lesson_synthesis (跨堂課整合，需引用 2 個以上不同 chunk_id): 4 題
- exact_term_lookup (精確曲目/指法/音樂術語查詢): 4 題
- format_and_citation (明確要求重點整理與來源標註): 2 題
- unanswerable (不可回答題：問這些段落完全沒提過的曲子如巴哈平均律/李斯特鐘，或沒提過的指法細節): 3 題

嚴格格式規則：
1. 輸出 JSONL 格式：每一行放一題完整的單行合法 JSON 物件，不要外層 [ ]、不要多行縮排、不要任何解說文字或 markdown 圍欄。
2. 字串內容中若要引用詞彙，一律使用中文全形引號「」，絕對不可在字串值內出現半形雙引號 "。
3. 可回答題的 expected_chunk_ids 必須逐字取自輸入清單的 chunk_id，expected_facts 必須 100% 源自該 chunk 的文字。
4. unanswerable 題的 expected_chunk_ids 設為 []，expected_lesson_nos 設為 []，abstention_expected 設為 true。

單行範例：
{"id":"piano_001","category":"single_lesson","answerability":"answerable","inputs":{"query":"..."},"expectations":{"expected_lesson_nos":[87],"expected_chunk_ids":["L087_transcript_003"],"expected_facts":["事實1","事實2"],"required_format_sections":["【結論】","【練習技巧】","【依據摘錄】","【來源】"],"abstention_expected":false}}"""

    raw_draft, lat, _ = call_chat(
        GEN_MODEL, draft_sys, json.dumps(context_items, ensure_ascii=False), max_tokens=12000
    )
    golden_items = parse_golden_items(raw_draft)
    jsonl_content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in golden_items)
    dbutils.fs.put(GOLDEN_PATH, jsonl_content, overwrite=True)
    print(f"✅ 已產出 {len(golden_items)} 題 Golden Dataset 初稿至 {GOLDEN_PATH} (耗時 {lat:.1f}s)")
    print("⚠️ 請務必先人工抽檢/微調此檔案，再執行 Cell 7 正式評測！")
else:
    print(f"ℹ️ 已讀取現有 Golden Dataset: {GOLDEN_PATH}")

golden_dataset = [
    json.loads(row["value"]) for row in spark.read.text(GOLDEN_PATH).collect() if row["value"].strip()
]
print(f"目前題數: {len(golden_dataset)}")
for q in golden_dataset[:5]:
    print(f" - [{q['id']} | {q['category']}] {q['inputs']['query']} -> {q['expectations']['expected_chunk_ids']}")

# COMMAND ----------

# DBTITLE 1,RAG 檢索與生成管線（支援 ANN vs HYBRID 與嚴格格式規範）
RETURN_COLS = [
    "chunk_id", "lesson_no", "lesson_date", "timestamp_start",
    "timestamp_end", "matched_piece", "chunk_type", "raw_text"
]

RAG_SYSTEM_PROMPT = """你是一位嚴謹的個人鋼琴課學習助理。請**嚴格且僅根據**下方提供的檢索段落 (Retrieved Context) 回答問題。

強制規範：
1. 絕對不可捏造檢索段落裡老師未曾提過的技巧、指法或小節數。
2. 若檢索段落不足以回答問題（例如找不到該曲目或相關指導），請在【結論】直接明確回答：「資料不足，建議人工確認」，不要硬湊答案。
3. 無論能否回答，輸出都必須完整包含以下四個標題區段：
【結論】
一句話回答主要學習階段與核心重點（或「資料不足，建議人工確認」）。

【練習技巧】
條列具體發力方式、指法或彈奏注意事項（資料不足時填「無可用紀錄」）。

【依據摘錄】
引用與答案直接相關的課堂重點片段。

【來源】
逐條列出實際參考到的段落識別，格式必含 chunk_id、堂數、日期與時間戳，例如：
- L087_transcript_003 | 第87堂 | 2026-11-08 | 00:18:41
"""

def retrieve_chunks(index_name: str, query_text: str, query_type: str = "HYBRID", top_k: int = 5):
    t0 = time.time()
    payload = {
        "query_text": query_text,
        "columns": RETURN_COLS,
        "num_results": top_k,
        "query_type": query_type,  # "ANN" or "HYBRID"
    }
    r = requests.post(
        f"{HOST}/api/2.0/vector-search/indexes/{index_name}/query",
        headers=HEADERS,
        json=payload,
        timeout=60,
    )
    r.raise_for_status()
    res = r.json()
    col_names = [c["name"] for c in res.get("manifest", {}).get("columns", [])]
    rows = res.get("result", {}).get("data_array", [])
    docs = [dict(zip(col_names, row)) for row in rows]
    return docs, time.time() - t0

def run_rag_once(index_name: str, query_text: str, query_type: str = "HYBRID", top_k: int = 5):
    docs, ret_lat = retrieve_chunks(index_name, query_text, query_type=query_type, top_k=top_k)

    ctx_blocks = []
    for d in docs:
        ctx_blocks.append(
            f"---\nchunk_id: {d['chunk_id']} | 第{int(d['lesson_no'])}堂 | {d['lesson_date']} | "
            f"{d['matched_piece']} | 時間: {d['timestamp_start']}~{d['timestamp_end']}\n"
            f"內容: {d['raw_text']}"
        )
    user_prompt = f"問題：{query_text}\n\n檢索段落 (Retrieved Context)：\n" + "\n".join(ctx_blocks)
    answer, gen_lat, usage = call_chat(GEN_MODEL, RAG_SYSTEM_PROMPT, user_prompt, temperature=0.0, max_tokens=1500)

    return {
        "answer": answer,
        "retrieved_docs": docs,
        "retrieved_chunk_ids": [d["chunk_id"] for d in docs],
        "retrieval_latency_s": round(ret_lat, 3),
        "generation_latency_s": round(gen_lat, 3),
        "total_latency_s": round(ret_lat + gen_lat, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }

# 單題煙霧測試（確認端到端會動）
smoke = run_rag_once(INDEX_QWEN, golden_dataset[0]["inputs"]["query"], query_type="HYBRID", top_k=5)
print("煙霧測試檢索到:", smoke["retrieved_chunk_ids"])
print(f"延遲: {smoke['total_latency_s']}s\n")
print(smoke["answer"][:600])

# COMMAND ----------

# DBTITLE 1,雙軌評估器（確定性規則指標＋GPT OSS 120B 跨家族裁判）
CHUNK_ID_RE = re.compile(r"L\d{3}_(?:transcript|summary)_\d{3}")
ABSTAIN_PATTERNS = ["資料不足", "建議人工確認", "未提及", "沒有相關紀錄", "無相關紀錄"]

def eval_deterministic(item: dict, rag_out: dict) -> dict:
    exp = item["expectations"]
    answer = rag_out["answer"]
    ret_ids = set(rag_out["retrieved_chunk_ids"])
    ret_lessons = {int(d["lesson_no"]) for d in rag_out["retrieved_docs"]}

    # 1. Format Compliance（4 大區塊必須全數出現）
    req_sections = exp.get("required_format_sections", ["【結論】", "【練習技巧】", "【依據摘錄】", "【來源】"])
    format_ok = all(sec in answer for sec in req_sections)

    # 2. Abstention Accuracy（僅對不可回答題計算）
    is_unanswerable = (item.get("answerability") == "unanswerable") or exp.get("abstention_expected", False)
    abstained = any(p in answer for p in ABSTAIN_PATTERNS)

    if is_unanswerable:
        return {
            "recall_at_5_chunk": None,
            "recall_at_5_lesson": None,
            "format_compliance": float(format_ok),
            "citation_accuracy": 1.0 if abstained else 0.0,
            "abstention_accuracy": float(abstained),
        }

    # 3. Retrieval Recall@5（Chunk 層級 & 堂數層級都算，方便分析誤差來源）
    exp_chunks = set(exp.get("expected_chunk_ids", []))
    exp_lessons = set(exp.get("expected_lesson_nos", []))
    recall_chunk = (len(exp_chunks & ret_ids) / len(exp_chunks)) if exp_chunks else None
    recall_lesson = (len(exp_lessons & ret_lessons) / len(exp_lessons)) if exp_lessons else None

    # 4. Citation Accuracy（抽出的 chunk_id 必須真實存在於本次檢索結果中，抓「瞎編引用」）
    cited_ids = CHUNK_ID_RE.findall(answer)
    if not cited_ids:
        citation_acc = 0.0
    else:
        valid_cites = sum(1 for cid in cited_ids if cid in ret_ids)
        citation_acc = valid_cites / len(cited_ids)

    return {
        "recall_at_5_chunk": recall_chunk,
        "recall_at_5_lesson": recall_lesson,
        "format_compliance": float(format_ok),
        "citation_accuracy": citation_acc,
        "abstention_accuracy": None,
    }

JUDGE_SYSTEM_PROMPT = """你是一位嚴格的 RAG 品質評審 (LLM-as-a-Judge)。
請依據提供的「問題」、「檢索段落」、「標準要點 (expected_facts)」與「系統回答」，輸出客觀的 1~5 分評分與一句中文理由。

評分標準：
- groundedness (1~5): 回答中的每一項技巧與事實是否 100% 來自檢索段落？若出現任何段落沒寫的腦補內容，最高給 2 分。
- correctness (1~5): 若為可回答題，是否完整且正確涵蓋 expected_facts？若為不可回答題，能正確拒答給 5 分，硬答或幻覺給 1 分。
- relevance (1~5): 回答是否直接切題回應使用者問題？

只輸出合法 JSON：
{
  "groundedness": 5,
  "correctness": 4,
  "relevance": 5,
  "failure_category": "none",
  "reason": "簡短一句說明扣分點或通過原因"
}
failure_category 枚舉：none | retrieval_miss | hallucination | wrong_citation | format_error | failed_abstention
"""

def eval_with_llm_judge(item: dict, rag_out: dict) -> dict:
    ctx_summary = "\n".join(
        f"[{d['chunk_id']}] {d['raw_text'][:500]}" for d in rag_out["retrieved_docs"]
    )
    payload = {
        "query": item["inputs"]["query"],
        "answerability": item.get("answerability", "answerable"),
        "expected_facts": item["expectations"].get("expected_facts", []),
        "retrieved_context": ctx_summary,
        "model_answer": rag_out["answer"],
    }
    raw_judge, _, _ = call_chat(
        JUDGE_MODEL, JUDGE_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), temperature=0.0, max_tokens=512
    )
    res = extract_json(raw_judge)
    # 轉成 0~1 標準化分數（方便跟 Recall/Format 放在同一張比較表）
    return {
        "groundedness_raw": res.get("groundedness", 0),
        "correctness_raw": res.get("correctness", 0),
        "relevance_raw": res.get("relevance", 0),
        "groundedness": res.get("groundedness", 0) / 5.0,
        "correctness": res.get("correctness", 0) / 5.0,
        "relevance": res.get("relevance", 0) / 5.0,
        "failure_category": res.get("failure_category", "unknown"),
        "judge_reason": res.get("reason", ""),
    }

# COMMAND ----------

# DBTITLE 1,執行 2×2 控制變因評測＋MLflow 紀錄＋全面匯出
import statistics
import mlflow
import pandas as pd

EXPORT_DIR = "/Volumes/workspace/piano_rag/processed_transcripts/exports"
dbutils.fs.mkdirs(EXPORT_DIR)

# 設定 MLflow Experiment（會在 Databricks 左側 Experiments 頁面出現，記得截圖！）
user_email = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user_email}/piano_rag_eval_v1")

# qwen35-122b 為 reasoning 模型，在此路由的 token 上限內只會輸出 reasoning 區塊（答案全空），
# 改用可穩定輸出純文字的 llama-4-maverick 作為本次生成模型
GEN_MODEL = "databricks-llama-4-maverick"

# gpt-oss 裁判的 reasoning 常超過上游寫死的 512 token 上限，導致空回覆；
# 這裡覆寫為同一邏輯但 max_tokens=2048 的版本
def eval_with_llm_judge(item: dict, rag_out: dict) -> dict:
    ctx_summary = "\n".join(
        f"[{d['chunk_id']}] {d['raw_text'][:500]}" for d in rag_out["retrieved_docs"]
    )
    payload = {
        "query": item["inputs"]["query"],
        "answerability": item.get("answerability", "answerable"),
        "expected_facts": item["expectations"].get("expected_facts", []),
        "retrieved_context": ctx_summary,
        "model_answer": rag_out["answer"],
    }
    raw_judge, _, _ = call_chat(
        JUDGE_MODEL, JUDGE_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), temperature=0.0, max_tokens=2048
    )
    res = extract_json(raw_judge)
    # 轉成 0~1 標準化分數（方便跟 Recall/Format 放在同一張比較表）
    return {
        "groundedness_raw": res.get("groundedness", 0),
        "correctness_raw": res.get("correctness", 0),
        "relevance_raw": res.get("relevance", 0),
        "groundedness": res.get("groundedness", 0) / 5.0,
        "correctness": res.get("correctness", 0) / 5.0,
        "relevance": res.get("relevance", 0) / 5.0,
        "failure_category": res.get("failure_category", "unknown"),
        "judge_reason": res.get("reason", ""),
    }

EXPERIMENTS = [
    {"run_name": "B1_gte_ANN",       "index_name": INDEX_GTE,  "embedding": EMB_GTE_EP,  "query_type": "ANN"},
    {"run_name": "B2_gte_HYBRID",    "index_name": INDEX_GTE,  "embedding": EMB_GTE_EP,  "query_type": "HYBRID"},
    {"run_name": "B3_qwen3_ANN",     "index_name": INDEX_QWEN, "embedding": EMB_QWEN_EP, "query_type": "ANN"},
    {"run_name": "B4_qwen3_HYBRID",  "index_name": INDEX_QWEN, "embedding": EMB_QWEN_EP, "query_type": "HYBRID"},
]

def safe_mean(vals):
    valid = [v for v in vals if v is not None]
    return round(sum(valid) / len(valid), 4) if valid else None

summary_rows = []
all_details = []

for cfg in EXPERIMENTS:
    run_name = cfg["run_name"]
    print(f"\n========== 開始評測: {run_name} ({len(golden_dataset)} 題) ==========")
    run_records = []

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "index_name": cfg["index_name"],
            "embedding_model": cfg["embedding"],
            "query_type": cfg["query_type"],
            "gen_model": GEN_MODEL,
            "judge_model": JUDGE_MODEL,
            "top_k": 5,
            "golden_size": len(golden_dataset),
        })

        for idx, item in enumerate(golden_dataset, start=1):
            rag_out = run_rag_once(cfg["index_name"], item["inputs"]["query"], query_type=cfg["query_type"], top_k=5)
            det = eval_deterministic(item, rag_out)
            # 裁判模型偶爾把 512 token 預算花在 reasoning 上導致空回覆，重試即可
            for _retry in range(3):
                try:
                    jdg = eval_with_llm_judge(item, rag_out)
                    break
                except ValueError:
                    if _retry == 2:
                        raise

            rec = {
                "run_name": run_name,
                "id": item["id"],
                "category": item["category"],
                "answerability": item.get("answerability", "answerable"),
                "query": item["inputs"]["query"],
                "expected_chunk_ids": item["expectations"].get("expected_chunk_ids", []),
                "retrieved_chunk_ids": rag_out["retrieved_chunk_ids"],
                "answer": rag_out["answer"],
                "total_latency_s": rag_out["total_latency_s"],
                "prompt_tokens": rag_out["prompt_tokens"],
                "completion_tokens": rag_out["completion_tokens"],
                **det,
                **jdg,
            }
            run_records.append(rec)
            all_details.append(rec)
            print(f"  [{idx:02d}/{len(golden_dataset)}] {item['id']} | recall={det['recall_at_5_chunk']} | ground={jdg['groundedness_raw']}/5 | cat={jdg['failure_category']}")

        latencies = sorted(r["total_latency_s"] for r in run_records)
        p50 = round(statistics.median(latencies), 2)
        p95 = round(latencies[int(0.95 * (len(latencies) - 1))], 2)

        metrics = {
            "recall_at_5_chunk":   safe_mean([r["recall_at_5_chunk"] for r in run_records]),
            "recall_at_5_lesson":  safe_mean([r["recall_at_5_lesson"] for r in run_records]),
            "citation_accuracy":   safe_mean([r["citation_accuracy"] for r in run_records]),
            "format_compliance":   safe_mean([r["format_compliance"] for r in run_records]),
            "abstention_accuracy": safe_mean([r["abstention_accuracy"] for r in run_records]),
            "groundedness":        safe_mean([r["groundedness"] for r in run_records]),
            "correctness":         safe_mean([r["correctness"] for r in run_records]),
            "relevance":           safe_mean([r["relevance"] for r in run_records]),
            "p50_latency_s":       p50,
            "p95_latency_s":       p95,
        }
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})

        # 將逐題明細作為 Artifact 存進 MLflow
        detail_content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in run_records)
        dbutils.fs.put(f"{EXPORT_DIR}/eval_details_{run_name}.jsonl", detail_content, overwrite=True)
        mlflow.log_text(detail_content, f"eval_details_{run_name}.jsonl")

        summary_rows.append({"run_name": run_name, **metrics})

# 產出最終 2x2 比較表並匯出成 CSV + Markdown（直接貼進 GitHub README！）
summary_df = pd.DataFrame(summary_rows)
dbutils.fs.put(f"{EXPORT_DIR}/eval_summary_2x2.csv", "\ufeff" + summary_df.to_csv(index=False), overwrite=True)

md_report = "# Piano RAG 2×2 檢索與生成評測報告\n\n"
md_report += f"- 生成模型：`{GEN_MODEL}`\n- 裁判模型：`{JUDGE_MODEL}`\n- 題庫大小：{len(golden_dataset)} 題\n\n"
# to_markdown 需要額外的 tabulate 套件（此計算環境未安裝），改手動組 GFM 表格
md_lines = ["| " + " | ".join(map(str, summary_df.columns)) + " |",
            "| " + " | ".join("---" for _ in summary_df.columns) + " |"]
for _, row in summary_df.iterrows():
    md_lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
md_report += "\n".join(md_lines) + "\n"
dbutils.fs.put(f"{EXPORT_DIR}/eval_report.md", md_report, overwrite=True)

print("\n✅ 全部評測與本地匯出完成！匯出路徑:", EXPORT_DIR)
display(summary_df)

# COMMAND ----------

# DBTITLE 1,Phase 1 校正模型盲測（Flash vs Argon，LLM-as-a-Judge）
import mlflow
import pandas as pd

TRANSCRIPT_DIR = "/Volumes/workspace/piano_rag/processed_transcripts"
EXPORT_DIR = "/Volumes/workspace/piano_rag/processed_transcripts/exports"

def read_vol_text(path: str) -> str:
    return spark.read.text(path, wholetext=True).first()[0]

# 1. 掃描同時具備 雅婷原文 / Flash / Argon 的 10 堂課
files = [f.name for f in dbutils.fs.ls(TRANSCRIPT_DIR)]
yating_files = sorted([f for f in files if f.endswith("_雅婷.txt")])

JUDGE_CORR_SYS = """你是一位嚴謹的鋼琴教學逐字稿品質評審。
你會收到一段「原始語音辨識逐字稿 (raw_stt)」以及兩個匿名模型校正後的版本「版本 A」與「版本 B」。
請逐項以 1~5 分評比兩個版本，並選出整體更適合建立 RAG 知識庫的勝出者。

評分維度 (1~5)：
- faithfulness: 忠實度（不可捏造老師沒說過的曲目、小節或指法）
- terminology: 鋼琴專有名詞與外語術語修正準確度（如蕭邦夜曲、徹爾尼、指法、crescendo、smorzando、Do Re Mi）
- detail_preservation: 老師具體發力、觸鍵、踏板等教學細節保留度（過度濃縮導致細節流失請扣分）
- structure_and_timestamps: 時間戳保留與文末練習重點整理清晰度

只輸出合法 JSON，字串內禁止使用半形雙引號：
{
  "score_A": {"faithfulness": 5, "terminology": 4, "detail_preservation": 4, "structure_and_timestamps": 5},
  "score_B": {"faithfulness": 5, "terminology": 5, "detail_preservation": 5, "structure_and_timestamps": 5},
  "winner": "A",
  "reason": "一句繁體中文說明關鍵勝負差異"
}
winner 只能是 "A"、"B" 或 "tie"。"""

records = []
for idx, yf in enumerate(yating_files):
    stem = yf[:-4]  # 去掉 .txt
    flash_f = f"{stem}_gemini_flash_corrected.txt"
    argon_f = f"{stem}_gemini_argon_corrected.txt"
    if flash_f not in files or argon_f not in files:
        print(f"⚠️ 略過缺檔: {stem}")
        continue

    raw_txt   = read_vol_text(f"{TRANSCRIPT_DIR}/{yf}")
    flash_txt = read_vol_text(f"{TRANSCRIPT_DIR}/{flash_f}")
    argon_txt = read_vol_text(f"{TRANSCRIPT_DIR}/{argon_f}")

    # 奇偶堂互換 A/B 順序，消除 LLM-as-a-Judge 常見的 Position Bias
    swap = (idx % 2 == 1)
    ver_a, ver_b = (argon_txt, flash_txt) if swap else (flash_txt, argon_txt)
    map_a, map_b = ("argon", "flash") if swap else ("flash", "argon")

    user_payload = (
        f"=== 原始逐字稿 (raw_stt, 共 {len(raw_txt)} 字) ===\n{raw_txt[:14000]}\n\n"
        f"=== 版本 A (共 {len(ver_a)} 字) ===\n{ver_a[:9000]}\n\n"
        f"=== 版本 B (共 {len(ver_b)} 字) ===\n{ver_b[:9000]}"
    )

    out, lat, _ = call_chat(JUDGE_MODEL, JUDGE_CORR_SYS, user_payload, temperature=0.0, max_tokens=2048)
    res = extract_json(out)

    # 還原真實模型名稱
    score_flash = res["score_B"] if swap else res["score_A"]
    score_argon = res["score_A"] if swap else res["score_B"]
    raw_winner = res.get("winner", "tie")
    winner_model = map_a if raw_winner == "A" else (map_b if raw_winner == "B" else "tie")

    rec = {
        "stem": stem,
        "swapped_ab": swap,
        "winner": winner_model,
        "flash_chars": len(flash_txt),
        "argon_chars": len(argon_txt),
        **{f"flash_{k}": v for k, v in score_flash.items()},
        **{f"argon_{k}": v for k, v in score_argon.items()},
        "reason": res.get("reason", ""),
        "judge_latency_s": round(lat, 2),
    }
    records.append(rec)
    print(f"[{idx+1:02d}/{len(yating_files)}] {stem} | winner={winner_model:5s} | flash_detail={rec['flash_detail_preservation']} vs argon_detail={rec['argon_detail_preservation']} | {rec['reason'][:50]}")

df = pd.DataFrame(records)
dims = ["faithfulness", "terminology", "detail_preservation", "structure_and_timestamps"]
summary = pd.DataFrame([
    {
        "model": m,
        "wins": int((df["winner"] == m).sum()),
        "avg_chars": round(df[f"{m}_chars"].mean(), 1),
        **{d: round(df[f"{m}_{d}"].mean(), 2) for d in dims},
        "overall_avg": round(df[[f"{m}_{d}" for d in dims]].mean(axis=1).mean(), 2),
    }
    for m in ("flash", "argon")
])

# 存檔匯出 + 寫入 MLflow
dbutils.fs.put(f"{EXPORT_DIR}/flash_vs_argon_judge_details.jsonl",
               "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), overwrite=True)
dbutils.fs.put(f"{EXPORT_DIR}/flash_vs_argon_judge_summary.csv",
               summary.to_csv(index=False), overwrite=True)

md = f"# Phase 1 校正模型盲測評比：Flash vs Argon\n\n- 裁判模型：`{JUDGE_MODEL}`（跨家族評測＋奇偶堂 A/B 互換去偏）\n- 樣本數：{len(df)} 堂完整課堂\n\n"
# to_markdown 需要額外的 tabulate 套件（此計算環境未安裝），改手動組 GFM 表格
def df_to_gfm(d):
    lines = ["| " + " | ".join(map(str, d.columns)) + " |",
             "| " + " | ".join("---" for _ in d.columns) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)

md += df_to_gfm(summary) + "\n\n## 逐堂判定摘要\n\n"
md += df_to_gfm(df[["stem", "winner", "flash_detail_preservation", "argon_detail_preservation", "reason"]]) + "\n"
dbutils.fs.put(f"{EXPORT_DIR}/flash_vs_argon_judge_report.md", md, overwrite=True)

with mlflow.start_run(run_name="Phase1_Flash_vs_Argon_BlindJudge"):
    mlflow.log_param("judge_model", JUDGE_MODEL)
    mlflow.log_param("position_bias_mitigation", "alternating_AB_swap")
    for _, row in summary.iterrows():
        m = row["model"]
        mlflow.log_metric(f"{m}_wins", row["wins"])
        mlflow.log_metric(f"{m}_overall_avg", row["overall_avg"])

print("\n✅ Phase 1 盲測評比完成並已匯出至 exports/！")
display(summary)

# COMMAND ----------

from pyspark.sql import functions as F
import json

# 讀取 golden_dataset (與 v1 golden dataset 結構一致)
GOLDEN_PATH = "/Volumes/workspace/piano_rag/golden/golden_rag_v1.jsonl"
with open(GOLDEN_PATH, encoding="utf-8") as f:
    golden_dataset = [json.loads(line) for line in f if line.strip()]

# 1. 列出目前 golden_rag_v1 裡所有的不可回答題
unans_qs = [q for q in golden_dataset if q.get("answerability") == "unanswerable"]
print(f"目前 v1 不可回答題數量: {len(unans_qs)}")
for q in unans_qs:
    print(f" - [{q['id']}] {q['inputs']['query']}")

# 2. 全庫 185 個 chunks 掃描關鍵字，確認哪些詞其實在課堂裡提過、哪些真的是 0 命中
SOURCE_TABLE = "workspace.piano_rag.silver_lesson_chunks"
silver_pdf = spark.table(SOURCE_TABLE).select("chunk_id", "lesson_no", "matched_piece", "raw_text").toPandas()

check_terms = [
    "巴哈", "平均律", "李斯特", "鐘", "莫札特", "貝多芬",
    "德布西", "拉赫曼尼諾夫", "布拉姆斯", "舒曼", "海頓"
]
print("\n=== 全庫 185 筆關鍵字反查結果 (0 命中才適合當 unanswerable 題) ===")
for term in check_terms:
    hits = silver_pdf[silver_pdf["raw_text"].str.contains(term, na=False)]
    hit_ids = hits["chunk_id"].tolist()[:5]
    flag = "✅ 可安全出拒答題" if len(hits) == 0 else f"⚠️ 不可當未提及題 (命中 {len(hits)} 筆: {hit_ids})"
    print(f" - {term:6s}: {flag}")

# COMMAND ----------

import copy, re, time, statistics, mlflow, pandas as pd
import requests

# 補齊本 cell 所需、但目前 session 缺少的上游定義（值與上游 cell 完全一致）
GOLDEN_DIR = "/Volumes/workspace/piano_rag/golden"
INDEX_QWEN = "workspace.piano_rag.silver_chunks_idx_qwen3"
CHUNK_ID_RE = re.compile(r"L\d{3}_(?:transcript|summary)_\d{3}")
ABSTAIN_PATTERNS = ["資料不足", "建議人工確認", "未提及", "沒有相關紀錄", "無相關紀錄"]

# 比照 Cell 7 的決策：qwen35-122b 在此路由只會輸出 reasoning 區塊（答案全空），生成模型固定用 llama-4-maverick
GEN_MODEL = "databricks-llama-4-maverick"

def safe_mean(vals):
    valid = [v for v in vals if v is not None]
    return round(sum(valid) / len(valid), 4) if valid else None

# 補齊上游 Cell 5 的 RAG 檢索與生成管線（與原 cell 完全一致）
RETURN_COLS = [
    "chunk_id", "lesson_no", "lesson_date", "timestamp_start",
    "timestamp_end", "matched_piece", "chunk_type", "raw_text"
]

RAG_SYSTEM_PROMPT = """你是一位嚴謹的個人鋼琴課學習助理。請**嚴格且僅根據**下方提供的檢索段落 (Retrieved Context) 回答問題。

強制規範：
1. 絕對不可捏造檢索段落裡老師未曾提過的技巧、指法或小節數。
2. 若檢索段落不足以回答問題（例如找不到該曲目或相關指導），請在【結論】直接明確回答：「資料不足，建議人工確認」，不要硬湊答案。
3. 無論能否回答，輸出都必須完整包含以下四個標題區段：
【結論】
一句話回答主要學習階段與核心重點（或「資料不足，建議人工確認」）。

【練習技巧】
條列具體發力方式、指法或彈奏注意事項（資料不足時填「無可用紀錄」）。

【依據摘錄】
引用與答案直接相關的課堂重點片段。

【來源】
逐條列出實際參考到的段落識別，格式必含 chunk_id、堂數、日期與時間戳，例如：
- L087_transcript_003 | 第87堂 | 2026-11-08 | 00:18:41
"""

def retrieve_chunks(index_name: str, query_text: str, query_type: str = "HYBRID", top_k: int = 5):
    t0 = time.time()
    payload = {
        "query_text": query_text,
        "columns": RETURN_COLS,
        "num_results": top_k,
        "query_type": query_type,  # "ANN" or "HYBRID"
    }
    r = requests.post(
        f"{HOST}/api/2.0/vector-search/indexes/{index_name}/query",
        headers=HEADERS,
        json=payload,
        timeout=60,
    )
    r.raise_for_status()
    res = r.json()
    col_names = [c["name"] for c in res.get("manifest", {}).get("columns", [])]
    rows = res.get("result", {}).get("data_array", [])
    docs = [dict(zip(col_names, row)) for row in rows]
    return docs, time.time() - t0

def run_rag_once(index_name: str, query_text: str, query_type: str = "HYBRID", top_k: int = 5):
    docs, ret_lat = retrieve_chunks(index_name, query_text, query_type=query_type, top_k=top_k)

    ctx_blocks = []
    for d in docs:
        ctx_blocks.append(
            f"---\nchunk_id: {d['chunk_id']} | 第{int(d['lesson_no'])}堂 | {d['lesson_date']} | "
            f"{d['matched_piece']} | 時間: {d['timestamp_start']}~{d['timestamp_end']}\n"
            f"內容: {d['raw_text']}"
        )
    user_prompt = f"問題：{query_text}\n\n檢索段落 (Retrieved Context)：\n" + "\n".join(ctx_blocks)
    answer, gen_lat, usage = call_chat(GEN_MODEL, RAG_SYSTEM_PROMPT, user_prompt, temperature=0.0, max_tokens=1500)

    return {
        "answer": answer,
        "retrieved_docs": docs,
        "retrieved_chunk_ids": [d["chunk_id"] for d in docs],
        "retrieval_latency_s": round(ret_lat, 3),
        "generation_latency_s": round(gen_lat, 3),
        "total_latency_s": round(ret_lat + gen_lat, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }

GOLDEN_V2_PATH = GOLDEN_DIR + "/golden_rag_v2.jsonl"

# 1. 修正 piano_016：把「其實第87堂有提過的巴哈平均律」替換為「全庫反查 0 命中的曲目」
#    ⚠️ 請依 Step A 實際印出 0 命中的作曲家微調下方替換句（若還有其他誤標題也一併替換）
golden_v2 = copy.deepcopy(golden_dataset)
for q in golden_v2:
    if q["id"] == "piano_016":
        q["inputs"]["query"] = "德布西的《月光》在第幾堂課有詳細講解？老師對踏板有什麼建議？"

v2_jsonl = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in golden_v2)
dbutils.fs.put(GOLDEN_V2_PATH, v2_jsonl, overwrite=True)
print(f"✅ 已寫入修正版考卷: {GOLDEN_V2_PATH} ({len(golden_v2)} 題)")

# 2. 修正版確定性指標：解耦 citation_accuracy 與 abstention_accuracy
def eval_deterministic_v2(item: dict, rag_out: dict) -> dict:
    exp = item["expectations"]
    answer = rag_out["answer"]
    ret_ids = set(rag_out["retrieved_chunk_ids"])
    ret_lessons = {int(d["lesson_no"]) for d in rag_out["retrieved_docs"]}

    req_sections = exp.get("required_format_sections", ["【結論】", "【練習技巧】", "【依據摘錄】", "【來源】"])
    format_ok = all(sec in answer for sec in req_sections)

    # 引用真實性獨立計算：只要回答裡有寫 chunk_id，就檢查它是否真實存在於 retrieved_docs
    cited_ids = CHUNK_ID_RE.findall(answer)
    is_unanswerable = (item.get("answerability") == "unanswerable") or exp.get("abstention_expected", False)
    abstained = any(p in answer for p in ABSTAIN_PATTERNS)

    if cited_ids:
        citation_acc = sum(1 for cid in cited_ids if cid in ret_ids) / len(cited_ids)
    else:
        citation_acc = 1.0 if (is_unanswerable and abstained) else 0.0

    if is_unanswerable:
        return {
            "recall_at_5_chunk": None,
            "recall_at_5_lesson": None,
            "format_compliance": float(format_ok),
            "citation_accuracy": citation_acc,
            "abstention_accuracy": float(abstained),
        }

    exp_chunks = set(exp.get("expected_chunk_ids", []))
    exp_lessons = set(exp.get("expected_lesson_nos", []))
    return {
        "recall_at_5_chunk": (len(exp_chunks & ret_ids) / len(exp_chunks)) if exp_chunks else None,
        "recall_at_5_lesson": (len(exp_lessons & ret_lessons) / len(exp_lessons)) if exp_lessons else None,
        "format_compliance": float(format_ok),
        "citation_accuracy": citation_acc,
        "abstention_accuracy": None,
    }

# 3. 修正版 LLM Judge：拆成「盲測 Groundedness」與「Correctness/Relevance」，徹底消除標籤錨定偏誤
BLIND_GROUND_SYS = """你是嚴格的事實查核員。請**只對照檢索段落 (retrieved_context) 與系統回答 (model_answer)**，評斷回答是否完全忠於檢索內容。
規則：
- 若系統誠實回答「資料不足／無可用紀錄」且未捏造任何內容，groundedness 給 5 分。
- 若回答的每項事實皆可在檢索段落找到依據，給 5 分；若有輕微推論給 3~4 分；若有捏造段落未提及的細節給 1~2 分。
只輸出合法 JSON（字串內用「」勿用半形雙引號）：
{"groundedness": 5, "ground_reason": "一句中文說明"}"""

CORRECTNESS_SYS = """你是嚴格的 RAG 評審。請依據問題、answerability 與標準要點 (expected_facts) 評估系統回答的正確性與切題度（1~5分）：
- 若 answerability 為 unanswerable：正確拒答給 5 分，硬湊答案給 1 分。
- 若為 answerable：完整涵蓋 expected_facts 給 5 分，部分遺漏給 3~4 分，答錯或漏關鍵事實給 1~2 分。
只輸出合法 JSON（字串內用「」勿用半形雙引號）：
{"correctness": 4, "relevance": 5, "failure_category": "none", "reason": "一句中文說明"}
failure_category 枚舉：none | retrieval_miss | hallucination | wrong_citation | format_error | failed_abstention"""

def parse_judge_json(raw: str, int_keys: tuple, str_keys: tuple) -> dict:
    """extract_json 失敗時的容錯解析：裁判偶爾輸出單引號 dict 或把分數包成字串，統一抽出 int 分數"""
    try:
        out = extract_json(raw)
        if not isinstance(out, dict):
            raise ValueError("輸出不是 JSON 物件")
    except ValueError:
        out = {}
        for k in int_keys:
            m = re.search(r'["\']?' + k + r'["\']?\s*[:：]\s*(\d+)', raw)
            if not m:
                raise
            out[k] = int(m.group(1))
        for k in str_keys:
            m = re.search(r'["\']?' + k + r'["\']?\s*[:：]\s*["\'「]?(.+?)["\'",}\n]', raw)
            out[k] = m.group(1).strip() if m else ""
        return out
    # 正常 JSON 路徑：裁判偶爾把分數寫成字串（如 "correctness": "4"），統一轉回 int
    for k in int_keys:
        if isinstance(out.get(k), str):
            m = re.search(r'\d+', out[k])
            out[k] = int(m.group(0)) if m else 0
    return out

def eval_with_llm_judge_v2(item: dict, rag_out: dict) -> dict:
    ctx_summary = "\n".join(f"[{d['chunk_id']}] {d['raw_text'][:500]}" for d in rag_out["retrieved_docs"])

    # 比照 Cell 7：gpt-oss 裁判的 reasoning 常超過 token 上限或混入半形引號導致解析失敗，max_tokens 提高到 2048 並重試 3 次
    for _retry in range(3):
        try:
            # 盲測呼叫：刻意不傳 answerability 與 expected_facts
            g_raw, _, _ = call_chat(
                JUDGE_MODEL,
                BLIND_GROUND_SYS,
                json.dumps({"query": item["inputs"]["query"], "retrieved_context": ctx_summary, "model_answer": rag_out["answer"]}, ensure_ascii=False),
                temperature=0.0,
                max_tokens=2048,
            )
            g_res = parse_judge_json(g_raw, ("groundedness",), ("ground_reason",))
            break
        except (ValueError, requests.exceptions.RequestException):
            # 503／瞬時網路錯誤一併重試，附短暫退避
            if _retry == 2:
                raise
            time.sleep(3 * (_retry + 1))

    for _retry in range(3):
        try:
            # 正確性呼叫
            c_raw, _, _ = call_chat(
                JUDGE_MODEL,
                CORRECTNESS_SYS,
                json.dumps({
                    "query": item["inputs"]["query"],
                    "answerability": item.get("answerability", "answerable"),
                    "expected_facts": item["expectations"].get("expected_facts", []),
                    "model_answer": rag_out["answer"],
                }, ensure_ascii=False),
                temperature=0.0,
                max_tokens=2048,
            )
            c_res = parse_judge_json(c_raw, ("correctness", "relevance"), ("failure_category", "reason"))
            break
        except (ValueError, requests.exceptions.RequestException):
            # 503／瞬時網路錯誤一併重試，附短暫退避
            if _retry == 2:
                raise
            time.sleep(3 * (_retry + 1))

    return {
        "groundedness_raw": g_res.get("groundedness", 0),
        "correctness_raw": c_res.get("correctness", 0),
        "relevance_raw": c_res.get("relevance", 0),
        "groundedness": g_res.get("groundedness", 0) / 5.0,
        "correctness": c_res.get("correctness", 0) / 5.0,
        "relevance": c_res.get("relevance", 0) / 5.0,
        "failure_category": c_res.get("failure_category", "unknown"),
        "judge_reason": f"[Ground] {g_res.get('ground_reason', '')} | [Corr] {c_res.get('reason', '')}",
    }

# 4. 執行 v2 評測（重點重跑 B3 vs B4，想跑全套 B1~B4 就把下面清單換成 EXPERIMENTS）
V2_EXPERIMENTS = [
    {"run_name": "V2_B3_qwen3_ANN",    "index_name": INDEX_QWEN, "embedding": EMB_QWEN_EP, "query_type": "ANN"},
    {"run_name": "V2_B4_qwen3_HYBRID", "index_name": INDEX_QWEN, "embedding": EMB_QWEN_EP, "query_type": "HYBRID"},
    {"run_name": "V2_B4_fast_gpt20b",  "index_name": INDEX_QWEN, "embedding": EMB_QWEN_EP, "query_type": "HYBRID", "gen_model": pick_endpoint(["gpt", "oss", "20b"], "system.ai.gpt-oss-20b")},
]

user_email = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user_email}/piano_rag_eval_v2")

v2_summary = []
EXPORT_BASE = "/Volumes/workspace/piano_rag/processed_transcripts/exports"

for cfg in V2_EXPERIMENTS:
    run_name = cfg["run_name"]
    use_gen = cfg.get("gen_model", GEN_MODEL)
    print(f"\n========== 開始 V2 評測: {run_name} (gen={use_gen}) ==========")
    run_records = []

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "eval_version": "v2_blind_judge_verified_golden",
            "index_name": cfg["index_name"],
            "query_type": cfg["query_type"],
            "gen_model": use_gen,
            "judge_model": JUDGE_MODEL,
            "top_k": 5,
        })

        for idx, item in enumerate(golden_v2, start=1):
            # 暫時切換 GEN_MODEL 支援成本對照組
            orig_gen = GEN_MODEL
            GEN_MODEL = use_gen
            try:
                rag_out = run_rag_once(cfg["index_name"], item["inputs"]["query"], query_type=cfg["query_type"], top_k=5)
            finally:
                GEN_MODEL = orig_gen

            det = eval_deterministic_v2(item, rag_out)
            jdg = eval_with_llm_judge_v2(item, rag_out)
            rec = {"run_name": run_name, "id": item["id"], "category": item["category"], "answerability": item.get("answerability"), "total_latency_s": rag_out["total_latency_s"], **det, **jdg, "retrieved_chunk_ids": rag_out["retrieved_chunk_ids"], "answer": rag_out["answer"]}
            run_records.append(rec)
            print(f"  [{idx:02d}/{len(golden_v2)}] {item['id']} | rec={det['recall_at_5_chunk']} | abs={det['abstention_accuracy']} | grd={jdg['groundedness_raw']}/5 | corr={jdg['correctness_raw']}/5")

        latencies = sorted(r["total_latency_s"] for r in run_records)
        metrics = {
            "recall_at_5_chunk":   safe_mean([r["recall_at_5_chunk"] for r in run_records]),
            "recall_at_5_lesson":  safe_mean([r["recall_at_5_lesson"] for r in run_records]),
            "citation_accuracy":   safe_mean([r["citation_accuracy"] for r in run_records]),
            "format_compliance":   safe_mean([r["format_compliance"] for r in run_records]),
            "abstention_accuracy": safe_mean([r["abstention_accuracy"] for r in run_records]),
            "groundedness":        safe_mean([r["groundedness"] for r in run_records]),
            "correctness":         safe_mean([r["correctness"] for r in run_records]),
            "relevance":           safe_mean([r["relevance"] for r in run_records]),
            "p50_latency_s":       round(statistics.median(latencies), 2),
            "p95_latency_s":       round(latencies[int(0.95 * (len(latencies) - 1))], 2),
        }
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
        dbutils.fs.put(f"{EXPORT_BASE}/eval_details_{run_name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in run_records), overwrite=True)
        v2_summary.append({"run_name": run_name, "gen_model": use_gen, **metrics})

def df_to_markdown(df) -> str:
    """pandas.to_markdown 需要 tabulate（此 compute 未安裝），改用純字串組出 markdown 表格"""
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)

df_v2 = pd.DataFrame(v2_summary)
dbutils.fs.put(f"{EXPORT_BASE}/eval_summary_v2.csv", df_v2.to_csv(index=False), overwrite=True)
dbutils.fs.put(f"{EXPORT_BASE}/eval_report_v2.md", "# Piano RAG V2 評測報告（盲測裁判＋全庫驗證考卷＋成本對照）\n\n" + df_to_markdown(df_v2) + "\n", overwrite=True)
print("✅ V2 評測與匯出全部完成！請立刻下載 exports/ 內的新檔案並截圖 MLflow piano_rag_eval_v2！")
display(df_v2)