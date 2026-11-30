# Databricks notebook source
# MAGIC %pip install google-cloud-aiplatform
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,共用設定：Vertex client + 雅婷掃描 + prompt + 批次函式
import glob
import json
import os
import time
from google import genai
from google.genai import types

# 1. Vertex AI 授權 (GCP 服務帳戶 + trial credits)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/Volumes/workspace/piano_rag/raw_audio/piano-rag-poc-2603b368f397.json"
client = genai.Client(
    vertexai=True,
    project="piano-rag-poc",
    location="global",
    http_options=types.HttpOptions(api_version="v1beta1"),
)

# 2. 自動掃描所有雅婷逐字稿 (新增檔案後重跑即可，已完成的輸出會自動跳過)
transcripts_dir = "/Volumes/workspace/piano_rag/processed_transcripts"
stems = sorted(
    os.path.basename(p)[:-len(".txt")]
    for p in glob.glob(f"{transcripts_dir}/*_雅婷.txt")
)
print(f"共 {len(stems)} 份雅婷逐字稿")

# 3. 鋼琴領域字典 prompt
system_prompt = """
你是一個專業的鋼琴老師與文字編輯。以下是一段台灣鋼琴課的 帶有時間戳記的鋼琴課語音辨識草稿，裡面充滿了同音異字的錯字與沒有意義的發語詞。請幫我修正錯字、去除冗言贅字，並保留老師教導的所有技巧與細節。

【專屬領域字典 (請參考替換)】
- 宵夜 / 小方 -> 蕭邦夜曲
- 測你 -> 徹爾尼 (Czerny)
- 輸是濕的 -> 書是濕的
- 三芝 / 柿子 -> 三指 / 四指 (代表手指代號)
- christiano -> crescendo (漸強)
- 音符請改用 Do Re Mi Fa Sol La Si 表示 (例如: 發燒發 -> Fa Sol Fa)
- s more zen -> smorzando (逐漸消失)

【任務要求】
1. 修正同音錯字，還原成正確的鋼琴術語。
2. 去除老師哼唱或無意義狀聲詞。
3. 將修正後的內容重新分段，並在每個重要段落開頭，保留該段落大致的「起始時間戳記」（例如 [00:01:36]），方便我日後回聽錄音。
4. 在最後總結本段課程的「核心練習重點」與「指定曲目」。
"""


def correct_transcript(model, stem, suffix, max_retries=4):
    """校正單一逐字稿：已存在且非空的輸出自動跳過 (可續跑)；失敗時退避重試。"""
    in_path = f"{transcripts_dir}/{stem}.txt"
    out_path = f"{transcripts_dir}/{stem}{suffix}.txt"
    with open(in_path, encoding="utf-8") as f:
        draft = f.read()
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return {"stem": stem, "status": "skipped (exists)"}
    prompt = f"{system_prompt}\n\n【原始草稿】\n{draft}"
    for attempt in range(max_retries):
        try:
            t0 = time.time()
            response = client.models.generate_content(model=model, contents=prompt)
            latency = time.time() - t0
            text = response.text
            if not text or not text.strip():
                raise ValueError("empty response")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
            return {
                "stem": stem,
                "status": "ok",
                "latency_s": round(latency, 1),
                "in_chars": len(draft),
                "out_chars": len(text),
            }
        except Exception as e:
            wait = 30 * (attempt + 1)
            print(f"  ⚠️ {stem} 第 {attempt + 1} 次失敗: {type(e).__name__}: {str(e)[:180]}，{wait}s 後重試")
            time.sleep(wait)
    return {"stem": stem, "status": "FAILED"}


def run_batch(label, model, suffix, json_name):
    """批次執行並與舊紀錄合併 (skipped 不覆蓋舊的 ok 紀錄)。"""
    results = []
    for i, stem in enumerate(stems):
        print(f"[{label} {i + 1}/{len(stems)}] {stem} ...")
        r = correct_transcript(model, stem, suffix)
        r["route"] = "vertex"
        r["model"] = model
        print("   ", r)
        results.append(r)
        time.sleep(10)

    json_path = f"{transcripts_dir}/{json_name}"
    try:
        with open(json_path, encoding="utf-8") as f:
            merged = {x["stem"]: x for x in json.load(f)}
    except FileNotFoundError:
        merged = {}
    for r in results:
        if r.get("status") == "ok" or r["stem"] not in merged:
            merged[r["stem"]] = r
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=1)
    print(f"\n=== {label} 批次完成，{json_name} 共 {len(merged)} 筆 ===")

# COMMAND ----------

# DBTITLE 1,Vertex flash 批次 (gemini-3.8-flash)
# Vertex flash 批次：gemini-3.8-flash → <stem>_gemini_flash_corrected.txt
# 已存在的輸出自動跳過，延遲紀錄合併進 batch_results_flash_vertex.json
run_batch("flash", "gemini-3.8-flash", "_gemini_flash_corrected", "batch_results_flash_vertex.json")

# COMMAND ----------

# DBTITLE 1,Vertex argon 批次 (gemini-4-argon)
# Vertex argon 批次：gemini-4-argon → <stem>_gemini_argon_corrected.txt
# argon 系模型 free tier 額度為 0，只能走 Vertex (trial credits)
run_batch("argon", "gemini-4-argon", "_gemini_argon_corrected", "batch_results_argon_vertex.json")

# COMMAND ----------

# DBTITLE 1,Argon vs Flash 比較指標表
import json
import os
import re
import statistics

# Argon vs Flash 比較指標表 (需先執行格 2 共用設定)
# 資料列從輸出檔掃描建立；延遲紀錄取自兩個批次 JSON (Vertex 路線)

with open(f"{transcripts_dir}/batch_results_flash_vertex.json", encoding="utf-8") as f:
    flash_latency = {r["stem"]: r for r in json.load(f) if r.get("status") == "ok"}
with open(f"{transcripts_dir}/batch_results_argon_vertex.json", encoding="utf-8") as f:
    argon_latency = {r["stem"]: r for r in json.load(f) if r.get("status") == "ok"}


def quality_metrics(path):
    """從輸出檔計算內容品質指標"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    ts = re.findall(r"\[\d{2}:\d{2}:\d{2}\]", text)
    return {
        "out_chars": len(text),
        "蕭邦夜曲": text.count("蕭邦夜曲"),
        "徹爾尼/Czerny": text.count("徹爾尼") + text.count("Czerny"),
        "crescendo": text.lower().count("crescendo"),
        "smorzando": text.lower().count("smorzando"),
        "DoReMi": len(re.findall(r"\b(Do|Re|Mi|Fa|Sol|La|Si)\b", text)),
        "timestamps": len(ts),
        "總結區段": 1 if ("總結" in text or "練習重點" in text) else 0,
    }


rows = []
for tier, suffix, latency_map in (
    ("flash", "_gemini_flash_corrected", flash_latency),
    ("argon", "_gemini_argon_corrected", argon_latency),
):
    for stem in stems:
        p = f"{transcripts_dir}/{stem}{suffix}.txt"
        if not os.path.exists(p):
            continue
        q = quality_metrics(p)
        with open(f"{transcripts_dir}/{stem}.txt", encoding="utf-8") as f:
            in_chars = len(f.read())
        lat = latency_map.get(stem, {}).get("latency_s")
        rows.append({
            "tier": tier,
            "stem": stem,
            "latency_s": lat if lat is not None else "-",
            "in_chars": in_chars,
            **q,
        })

comparison_rows = rows

print(f"flash rows: {sum(1 for r in rows if r['tier'] == 'flash')} | argon rows: {sum(1 for r in rows if r['tier'] == 'argon')}")
print(f"{'檔案':<28} {'模型':<6} {'延遲s':>7} {'輸入字':>7} {'輸出字':>7} {'時間戳':>4} {'總結':>3}  術語命中 蕭/徹/cr/sm/DRM")
for r in rows:
    print(f"{r['stem']:<28} {r['tier']:<6} {r.get('latency_s', '-'):>7} {r.get('in_chars', '-'):>7} {r.get('out_chars', '-'):>7} {r.get('timestamps', 0):>4} {r.get('總結區段', 0):>3}  {r.get('蕭邦夜曲', 0)}/{r.get('徹爾尼/Czerny', 0)}/{r.get('crescendo', 0)}/{r.get('smorzando', 0)}/{r.get('DoReMi', 0)}")

for tier in ("flash", "argon"):
    ls = [r["latency_s"] for r in rows if r["tier"] == tier and isinstance(r["latency_s"], (int, float))]
    if ls:
        print(f"{tier} 平均延遲 (Vertex): {statistics.mean(ls):.1f}s (n={len(ls)})")