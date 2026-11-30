# Databricks notebook source
# DBTITLE 1,Overview
# MAGIC %skip
# MAGIC # Audio-to-Text Pipeline (語音轉文字)
# MAGIC
# MAGIC ## 概述
# MAGIC 此 Notebook 實作完整的語音轉文字管線，包含以下步驟：
# MAGIC
# MAGIC 1. **讀取音檔**：從 Unity Catalog Volume (`workspace.piano_rag.raw_audio`) 讀取 `.m4a` 鋼琴課錄音檔案
# MAGIC 2. **音檔切塊**：使用 `pydub` + `ffmpeg` 將大於 25MB 的音檔切割為片段（OpenAI Whisper API 限制），並降低位元率至 32kbps 壓縮
# MAGIC 3. **API 轉錄**：呼叫 OpenAI Whisper API 逐塊轉錄文字，再合併為完整逐字稿
# MAGIC 4. **幻覺過濾**：Whisper 模型在長段靜音或中文語音中容易產生重複性幻覺輸出，本管線實作兩層過濾機制：
# MAGIC    - **Segment 級過濾**：逐 segment 偵測重複子字串（4+ 字元片段出現 3 次以上）、單一字元佔比過高（>40%）、連續重複詞等幻覺模式，直接丟棄
# MAGIC    - **Chunk 級重複清理**：組合後的 chunk 文本以正則表達式偵測連續重複 5+ 次的短語片段（跨 segment 的重複模式），只保留一次
# MAGIC 5. **儲存結果**：
# MAGIC    - 結構化資料寫入 Bronze 級 Delta Table (`workspace.piano_rag.audio_transcripts`)
# MAGIC    - 純文字逐字稿存入 Volume (`workspace.piano_rag.processed_transcripts`)
# MAGIC
# MAGIC ### 轉錄品質控制
# MAGIC - 使用 `temperature=0` 降低隨機性
# MAGIC - 使用 `verbose_json` 格式取得 segment 級時間戳記，便於幻覺偵測
# MAGIC - 不使用 Whisper `prompt` 參數（會導致 API 將 prompt 原文重複回傳）
# MAGIC - 過濾統計（幻覺 segment 數 / 總 segment 數）記錄於 Delta Table 中
# MAGIC
# MAGIC ### 前置需求
# MAGIC - **OpenAI API Key**：需設定於 Databricks Secret Scope，請執行以下步驟：
# MAGIC   ```bash
# MAGIC   # 在 Databricks CLI 中建立 secret scope 並存入 API Key
# MAGIC   databricks secrets create-scope openai_scope
# MAGIC   databricks secrets put-secret openai_scope openai_api_key
# MAGIC   ```
# MAGIC   若尚未設定，此 Notebook 會在配置區塊提示您。

# COMMAND ----------

# DBTITLE 1,安裝依賴套件
# ============================================================
# Cell 1: 安裝依賴套件
# ============================================================
# pydub: 音檔切塊處理
# openai: 呼叫 Whisper API
# ffmpeg 已內建於 Databricks serverless compute，無需額外安裝

import subprocess

# 安裝缺少的套件（若已安裝則跳過）
subprocess.check_call(["pip", "install", "-q", "pydub", "openai"])

print("依賴套件安裝完成：pydub, openai")
print("ffmpeg:", subprocess.run(["which", "ffmpeg"], capture_output=True, text=True).stdout.strip())

# COMMAND ----------

# DBTITLE 1,全域配置
# ============================================================
# Cell 2: 全域配置
# ============================================================
import os
from openai import OpenAI

# --- 路徑配置 ---
RAW_AUDIO_VOLUME = "/Volumes/workspace/piano_rag/raw_audio"          # 原始音檔 Volume
PROCESSED_VOLUME = "/Volumes/workspace/piano_rag/processed_transcripts"  # 逐字稿輸出 Volume
CATALOG = "workspace"
SCHEMA = "piano_rag"
BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.audio_transcripts"               # Bronze Delta Table

# --- 切塊配置 ---
CHUNK_SIZE_MB = 20          # 每塊目標大小（MB），需小於 Whisper 的 25MB 限制
CHUNK_OVERLAP_MS = 1000     # 切塊重疊（毫秒），避免詞句被截斷
TARGET_BITRATE = "32k"      # 降低位元率以壓縮檔案大小（語音足夠）

# --- OpenAI API Key ---
# 方法 1：從 Databricks Secret 讀取（推薦）
# 請先設定：databricks secrets put-secret openai_scope openai_api_key
try:
    from databricks.sdk.runtime import dbutils
    OPENAI_API_KEY = dbutils.secrets.get(scope="openai_scope", key="openai_api_key")
    print("從 Databricks Secret 成功讀取 OpenAI API Key")
except Exception:
    # 方法 2：從環境變數讀取（fallback）
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "OPENAI_API_KEY_NOT_SET")
    if OPENAI_API_KEY:
        print("從環境變數讀取 OpenAI API Key（建議改用 Databricks Secret）")
    else:
        print("找不到 OpenAI API Key！請設定 Databricks Secret 或環境變數 OPENAI_API_KEY")
        print("設定方式：")
        print("  databricks secrets create-scope openai_scope")
        print("  databricks secrets put-secret openai_scope openai_api_key")
        OPENAI_API_KEY = None

# --- Whisper 模型設定 ---
WHISPER_MODEL = "whisper-1"   # OpenAI Whisper 模型名稱
WHISPER_LANGUAGE = "zh"       # 語言設定：中文（也可設 None 讓 API 自動偵測）

# 建立 OpenAI Client
if OPENAI_API_KEY:
    client = OpenAI(api_key=OPENAI_API_KEY)
    print(f"OpenAI Client 已建立（模型: {WHISPER_MODEL}）")

# COMMAND ----------

# DBTITLE 1,列出原始音檔
# ============================================================
# Cell 3: 列出原始音檔
# ============================================================
import os

def list_audio_files(volume_path):
    """列出 Volume 中所有 .m4a 檔案，並回傳檔案資訊清單。"""
    files = []
    for fname in sorted(os.listdir(volume_path)):
        fpath = os.path.join(volume_path, fname)
        if os.path.isfile(fpath) and fname.lower().endswith(".m4a"):
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            files.append({
                "filename": fname,
                "path": fpath,
                "size_mb": round(size_mb, 2),
                "needs_chunking": size_mb > CHUNK_SIZE_MB
            })
    return files

audio_files = list_audio_files(RAW_AUDIO_VOLUME)

print(f"找到 {len(audio_files)} 個音檔")
print(f"{'檔名':<35} {'大小(MB)':>10} {'需切塊':>8}")
print("-" * 55)
for f in audio_files:
    flag = "是" if f["needs_chunking"] else "否"
    print(f"{f['filename']:<35} {f['size_mb']:>10.2f} {flag:>8}")

needs_chunking_count = sum(1 for f in audio_files if f["needs_chunking"])
print(f"\n共 {needs_chunking_count} 個檔案需要切塊處理")

# COMMAND ----------

# DBTITLE 1,音檔切塊函式
# ============================================================
# Cell 4: 音檔切塊函式（pydub）
# ============================================================
# 使用 pydub 將音檔切塊，確保每塊小於 Whisper API 的 25MB 限制
# 策略：
#   1. 載入原始 .m4a 檔案
#   2. 降低位元率以壓縮大小（語音用 32kbps 足夠）
#   3. 計算每塊的時間長度（根據壓縮後大小反推）
#   4. 切塊時加入重疊，避免詞句被截斷

from pydub import AudioSegment
import tempfile
import os

def chunk_audio_file(file_info, target_mb=CHUNK_SIZE_MB, overlap_ms=CHUNK_OVERLAP_MS):
    """
    將音檔切塊並回傳各塊的檔案路徑清單。
    
    Args:
        file_info: dict，包含 filename, path, size_mb
        target_mb: 每塊目標大小（MB）
        overlap_ms: 切塊間重疊毫秒數
    
    Returns:
        list of dict，每個包含 chunk_path, chunk_index, start_ms, end_ms
    """
    fpath = file_info["path"]
    fname = file_info["filename"]
    
    print(f"  載入音檔: {fname} ({file_info['size_mb']:.2f} MB)")
    audio = AudioSegment.from_file(fpath, format="m4a")
    total_ms = len(audio)
    
    # 估算壓縮後的每分鐘大小（bytes）
    # 32kbps = 32 * 1024 / 8 bytes/sec = 4096 bytes/sec
    bytes_per_ms = int(TARGET_BITRATE.rstrip("k")) * 1024 / 8 / 1000  # bytes/ms
    chunk_ms = int(target_mb * 1024 * 1024 / bytes_per_ms)  # 毫秒數
    
    # 限制每塊最大時長（15 分鐘），避免過長音檔導致 Whisper 幻覺
    MAX_CHUNK_DURATION_MS = 15 * 60 * 1000  # 900,000 ms = 15 分鐘
    chunk_ms = min(chunk_ms, MAX_CHUNK_DURATION_MS)

    # 確保切塊不超過音檔總長度
    chunk_ms = min(chunk_ms, total_ms)
    
    chunks = []
    chunk_idx = 0
    pos = 0
    
    while pos < total_ms:
        end = min(pos + chunk_ms, total_ms)
        chunk = audio[pos:end]
        
        # 匯出為 mp3 格式（壓縮率較高）到暫存目錄
        chunk_name = f"{os.path.splitext(fname)[0]}_chunk{chunk_idx:03d}.mp3"
        chunk_path = os.path.join(tempfile.gettempdir(), chunk_name)
        chunk.export(chunk_path, format="mp3", bitrate=TARGET_BITRATE)
        
        chunk_size_mb = os.path.getsize(chunk_path) / (1024 * 1024)
        chunks.append({
            "chunk_path": chunk_path,
            "chunk_index": chunk_idx,
            "start_ms": pos,
            "end_ms": end,
            "chunk_size_mb": round(chunk_size_mb, 2)
        })
        
        print(f"    切塊 {chunk_idx}: {chunk_size_mb:.2f} MB, {pos/1000:.1f}s - {end/1000:.1f}s")
        
        # 移動位置（扣除重疊）
        pos = end - overlap_ms if end < total_ms else end
        chunk_idx += 1
    
    print(f"  切塊完成：共 {len(chunks)} 塊")
    return chunks

# COMMAND ----------

# DBTITLE 1,Whisper API 轉錄函式（含幻覺過濾）
# ============================================================
# Cell 5: Whisper API 轉錄函式（含幻覺過濾）
# ============================================================
# 改進重點：
#   1. 使用 verbose_json 取得 segment 級時間戳記
#   2. 加入 prompt 參數提供鋼琴課情境上下文
#   3. 逐 segment 偵測並過濾幻覺式重複輸出
#   4. 使用 temperature=0 降低隨機性

import time
import re
from collections import Counter

# 不使用 Whisper prompt 參數：
# Whisper API 的 prompt 是「續接上下文」，傳入指令式文字會導致 API 將
# prompt 原文重複回傳（幻覺）。語言已透過 language="zh" 指定，不需要 prompt。

def is_hallucinated_segment(text, min_chars=10):
    """
    偵測一個 segment 是否為 Whisper 幻覺。
    針對中文文本加強偵測（中文無空格分詞，不能用 whitespace split）：
    1. 重複子字串偵測（4+ 字元的片段出現 3 次以上）
    2. 單一字元佔比過高（>40% 為同一字元）
    3. 連續重複詞（空格分隔時）
    """
    text = text.strip()
    if len(text) < min_chars:
        return False

    # 1. 重複子字串偵測：4-8 字元的片段重複 3 次以上 → 幻覺
    for n in (4, 5, 6, 7, 8):
        if len(text) < n * 3:
            continue
        seen = set()
        for i in range(len(text) - n):
            substr = text[i:i+n]
            if substr in seen:
                continue
            if text.count(substr) >= 3:
                return True
            seen.add(substr)

    # 2. 單一字元佔比過高（超過 40% 為同一字元）→ 幻覺
    char_counter = Counter(text)
    most_common_char, most_common_count = char_counter.most_common(1)[0]
    if most_common_count / len(text) > 0.4:
        return True

    # 3. 空格分隔的連續重複詞（如 "1 2 1 2 1 2..."）→ 幻覺
    tokens = text.split()
    if len(tokens) >= 10:
        max_consecutive = 1
        current_consecutive = 1
        for i in range(1, len(tokens)):
            if tokens[i] == tokens[i-1]:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 1
        if max_consecutive > 5:
            return True

    return False

def strip_repetition_hallucination(text):
    """
    chunk 級別重複短語偵測與清理。
    per-segment filter 無法捕捉跨 segment 的重複模式（如「一二三」重複 300 次，
    每個 segment 只有 1-2 次），此函數在組合後的 chunk 文本上偵測並移除。
    使用正則表達式：偵測連續重複 5+ 次的 2-20 字元片段，只保留一次。
    """
    pattern = re.compile(r'(.{2,20}?)\1{4,}')

    def collapse(m):
        return m.group(1)

    cleaned = text
    for _ in range(5):
        new = pattern.sub(collapse, cleaned)
        if new == cleaned:
            break
        cleaned = new

    if len(cleaned) < len(text):
        removed = len(text) - len(cleaned)
        print(f"      [chunk級重複清理] 移除 {removed} 字元 ({len(text)} → {len(cleaned)})")

    return cleaned

def transcribe_chunk(chunk_info, max_retries=3):
    """
    呼叫 OpenAI Whisper API 轉錄單一切塊。
    使用 verbose_json 取得 segment 級時間戳記，並過濾幻覺 segment。
    Returns: dict with text, segments, hallucinated_count, total_segments
    """
    for attempt in range(max_retries):
        try:
            with open(chunk_info["chunk_path"], "rb") as audio_file:
                response = client.audio.transcriptions.create(
                    model=WHISPER_MODEL,
                    file=audio_file,
                    language=WHISPER_LANGUAGE,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                    temperature=0
                )
            segments = response.segments if hasattr(response, 'segments') else []
            clean_segments = []
            hallucinated_count = 0
            for seg in segments:
                seg_text = seg.text.strip() if hasattr(seg, 'text') else ""
                if is_hallucinated_segment(seg_text):
                    hallucinated_count += 1
                    print(f"      [過濾幻覺] {seg.start:.1f}s-{seg.end:.1f}s: {seg_text[:60]}...")
                else:
                    clean_segments.append({
                        "start": seg.start,
                        "end": seg.end,
                        "text": seg_text
                    })
            clean_text = " ".join(s["text"] for s in clean_segments)
            clean_text = strip_repetition_hallucination(clean_text)
            return {
                "text": clean_text,
                "segments": clean_segments,
                "hallucinated_count": hallucinated_count,
                "total_segments": len(segments)
            }
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"    重試 {attempt+1}/{max_retries} ({wait}s): {e}")
                time.sleep(wait)
            else:
                print(f"    轉錄失敗 (切塊 {chunk_info['chunk_index']}): {e}")
                return {"text": f"[轉錄失敗: {e}]", "segments": [], "hallucinated_count": 0, "total_segments": 0}

def transcribe_audio_file(file_info, chunks):
    """
    轉錄所有切塊，過濾幻覺後合併為完整逐字稿。
    Returns: dict with transcript, chunk_details, segments, hallucinated_segments, total_segments
    """
    full_transcript = []
    chunk_details = []
    total_hallucinated = 0
    total_segments = 0
    all_segments = []
    
    for chunk in chunks:
        print(f"  轉錄切塊 {chunk['chunk_index']}/{len(chunks)-1}...")
        result = transcribe_chunk(chunk)
        full_transcript.append(result["text"])
        chunk_details.append({
            "chunk_index": chunk["chunk_index"],
            "start_ms": chunk["start_ms"],
            "end_ms": chunk["end_ms"],
            "text": result["text"],
            "hallucinated_segments": result["hallucinated_count"],
            "total_segments": result["total_segments"]
        })
        total_hallucinated += result["hallucinated_count"]
        total_segments += result["total_segments"]
        for seg in result["segments"]:
            all_segments.append({
                "start": seg["start"] + chunk["start_ms"] / 1000,
                "end": seg["end"] + chunk["start_ms"] / 1000,
                "text": seg["text"]
            })
        if os.path.exists(chunk["chunk_path"]):
            os.remove(chunk["chunk_path"])
    
    combined_text = "\n".join(full_transcript)
    if total_hallucinated > 0:
        print(f"  過濾 {total_hallucinated}/{total_segments} 個幻覺 segment")
    
    return {
        "transcript": combined_text,
        "chunk_details": chunk_details,
        "segments": all_segments,
        "hallucinated_segments": total_hallucinated,
        "total_segments": total_segments
    }

# COMMAND ----------

# DBTITLE 1,主管線 - 處理所有音檔
# ============================================================
# Cell 6: 主管線 - 處理所有音檔
# ============================================================
# 遍歷所有音檔，執行切塊 -> 轉錄 -> 收集結果
# 此 cell 為整個管線的核心，處理時間取決於音檔數量和長度

import time
import json

all_results = []

print("=" * 60)
print("開始語音轉文字管線")
print("=" * 60)

# 處理音檔選項
# 1. 處理所有檔案（預設）:
# selected_files = audio_files  # 若要處理全部，保持此設定

# 2. 僅處理指定檔案（請取消下面註解，並選擇檔名）:
selected_files = [f for f in audio_files if f["filename"] == "20260824_鋼琴82.m4a"]

for i, file_info in enumerate(selected_files):
    print(f"\n[{i+1}/{len(selected_files)}] 處理: {file_info['filename']}")
    start_time = time.time()
    
    # Step 1: 切塊
    chunks = chunk_audio_file(file_info)
    
    # Step 2: 轉錄
    result = transcribe_audio_file(file_info, chunks)
    
    # Step 3: 收集結果
    elapsed = time.time() - start_time
    result["filename"] = file_info["filename"]
    result["file_path"] = file_info["path"]
    result["file_size_mb"] = file_info["size_mb"]
    result["num_chunks"] = len(chunks)
    result["processing_seconds"] = round(elapsed, 1)
    
    all_results.append(result)
    
    # 預覽前 200 字
    preview = result["transcript"][:200].replace("\n", " ")
    print(f"  完成 ({elapsed:.1f}s)")
    print(f"  逐字稿預覽: {preview}...")

print("\n" + "=" * 60)
print(f"管線完成！共處理 {len(all_results)} 個音檔")
print("=" * 60)

# COMMAND ----------

# DBTITLE 1,寫入 Bronze Delta Table
# ============================================================
# Cell 7: 建立 Bronze Delta Table 並寫入結構化逐字稿
# ============================================================
# 將轉錄結果寫入 Bronze 級別的 Delta Table
# 每一筆記錄代表一個音檔的完整轉錄結果

from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, IntegerType, ArrayType, MapType
)
from datetime import datetime, timezone

# 結構化逐字稿的 Schema
schema = StructType([
    StructField("filename", StringType(), True),
    StructField("file_path", StringType(), True),
    StructField("file_size_mb", DoubleType(), True),
    StructField("num_chunks", IntegerType(), True),
    StructField("processing_seconds", DoubleType(), True),
    StructField("transcript", StringType(), True),
    StructField("chunk_details", StringType(), True),
    StructField("segments", StringType(), True),
    StructField("hallucinated_segments", IntegerType(), True),
    StructField("total_segments", IntegerType(), True),
    StructField("processed_at", StringType(), True),
    StructField("whisper_model", StringType(), True),
    StructField("language", StringType(), True),
])

# 轉換結果為 Spark DataFrame
rows = []
now = datetime.now(timezone.utc).isoformat()

for r in all_results:
    rows.append((
        r["filename"],
        r["file_path"],
        r["file_size_mb"],
        r["num_chunks"],
        r["processing_seconds"],
        r["transcript"],
        json.dumps(r["chunk_details"], ensure_ascii=False),
        json.dumps(r.get("segments", []), ensure_ascii=False),
        r.get("hallucinated_segments", 0),
        r.get("total_segments", 0),
        now,
        WHISPER_MODEL,
        WHISPER_LANGUAGE,
    ))

df = spark.createDataFrame(rows, schema)

# 寫入 Bronze Delta Table（使用 MERGE 方式，避免重複執行時產生重複資料）
print(f"寫入 Delta Table: {BRONZE_TABLE}")
print(f"記錄數: {df.count()}")

# 使用 overwrite 模式（重新執行時取代舊資料）
df.write.format("delta").option("mergeSchema", "true").mode("overwrite").saveAsTable(BRONZE_TABLE)

print(f"寫入完成！{BRONZE_TABLE} 已建立。")

# 預覽
print("\n--- 預覽 ---")
display(spark.table(BRONZE_TABLE).select("filename", "file_size_mb", "num_chunks", "hallucinated_segments", "total_segments", "processing_seconds"))

# COMMAND ----------

# DBTITLE 1,儲存逐字稿至 Volume
# ============================================================
# Cell 8: 儲存純文字逐字稿至 Volume
# ============================================================
# 將每個音檔的完整逐字稿以 .txt 格式存入 processed_transcripts Volume
# 方便後續 RAG 系統或其他工具直接讀取

import os

# 確保輸出目錄存在
os.makedirs(PROCESSED_VOLUME, exist_ok=True)

print(f"儲存逐字稿至: {PROCESSED_VOLUME}")
print("-" * 50)

for r in all_results:
    # 從檔名取日期和編號 (例如 20260701_鋼琴78.m4a -> 20260701_鋼琴78.txt)
    base_name = os.path.splitext(r["filename"])[0]
    output_filename = f"{base_name}.txt"
    output_path = os.path.join(PROCESSED_VOLUME, output_filename)
    
    with open(output_path, "w", encoding="utf-8") as f:
        # 寫入元資料 + 逐字稿
        f.write(f"# 檔名: {r['filename']}\n")
        f.write(f"# 大小: {r['file_size_mb']} MB\n")
        f.write(f"# 切塊數: {r['num_chunks']}\n")
        f.write(f"# 轉錄模型: {WHISPER_MODEL}\n")
        f.write(f"# 語言: {WHISPER_LANGUAGE}\n")
        f.write(f"# 處理時間: {r['processing_seconds']}s\n")
        f.write("#" + "=" * 50 + "\n\n")
        f.write(r["transcript"])
    
    print(f"  已儲存: {output_filename}")

print("-" * 50)
print("所有逐字稿儲存完成！")

# 列出輸出目錄
print("\n輸出目錄內容：")
for f in sorted(os.listdir(PROCESSED_VOLUME)):
    if f.endswith(".txt"):
        fpath = os.path.join(PROCESSED_VOLUME, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {f}: {size_kb:.1f} KB")

# COMMAND ----------

# DBTITLE 1,驗證結果與摘要
# ============================================================
# Cell 9: 驗證結果與摘要
# ============================================================
# 最終驗證：檢查 Delta Table 與 Volume 中的資料是否正確

print("=" * 60)
print("管線執行摘要")
print("=" * 60)

# Delta Table 摘要
table_count = spark.table(BRONZE_TABLE).count()
print(f"\n1. Bronze Delta Table: {BRONZE_TABLE}")
print(f"   記錄數: {table_count}")

total_chunks = spark.table(BRONZE_TABLE).agg({"num_chunks": "sum"}).collect()[0][0]
print(f"   總切塊數: {total_chunks}")

total_processing = spark.table(BRONZE_TABLE).agg({"processing_seconds": "sum"}).collect()[0][0]
print(f"   總處理時間: {total_processing:.1f}s ({total_processing/60:.1f} min)")

# Volume 摘要
txt_files = [f for f in os.listdir(PROCESSED_VOLUME) if f.endswith(".txt")]
print(f"\n2. Volume: {PROCESSED_VOLUME}")
print(f"   逐字稿檔案數: {len(txt_files)}")

print("\n" + "=" * 60)
print("管線完成！下一步可使用這些逐字稿進行 RAG 或其他分析。")
print("=" * 60)

# COMMAND ----------

