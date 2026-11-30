# Databricks notebook source
# DBTITLE 1,安裝 GCP 與轉檔套件
# MAGIC %pip install google-cloud-speech google-cloud-storage pydub
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,驗證 GCP 認證與 Storage 權限
# 驗證 GCP 認證 + Storage 物件上傳權限（不呼叫 bucket.exists，避免需要 Storage Admin 角色）
storage_client = storage.Client()
bucket = storage_client.bucket(BUCKET_NAME)

try:
    blob = bucket.blob("_perm_test.txt")
    blob.upload_from_string("ok")
    print("✅ GCP 認證成功，Storage 上傳權限正常")
    blob.delete()
    print("✅ 測試物件已刪除")
except Exception as e:
    print(f"❌ GCP 認證/存取失敗: {e}")

# COMMAND ----------

# DBTITLE 1,GCP 語音轉文字全自動管線
def process_audio_pipeline(filename):
    print(f"\n🚀 開始處理: {filename}")
    m4a_path = os.path.join(INPUT_VOLUME, filename)
    flac_filename = filename.replace('.m4a', '.flac')
    flac_path = f"/tmp/{flac_filename}"
    
    # 步驟 A: 轉檔 (M4A 轉為單聲道 FLAC，GCP 辨識效果最佳)
    print("  🎵 正在轉換格式為 FLAC...")
    audio = AudioSegment.from_file(m4a_path, format="m4a")
    audio = audio.set_channels(1)  # 強制轉單聲道
    audio.export(flac_path, format="flac")
    print(f"  ✅ FLAC 轉檔完成 ({os.path.getsize(flac_path) / 1e6:.1f} MB)")
    
    # 步驟 B: 上傳至 Google Cloud Storage
    print("  ☁️ 正在上傳至 GCP Cloud Storage...")
    storage_client = storage.Client()
    bucket = storage_client.bucket(BUCKET_NAME)
    blob = bucket.blob(flac_filename)
    blob.upload_from_filename(flac_path)
    gcs_uri = f"gs://{BUCKET_NAME}/{flac_filename}"
    print(f"  ✅ 上傳完成: {gcs_uri}")
    
    # 步驟 C: 呼叫 GCP Speech-to-Text API (長音訊非同步辨識)
    print("  🧠 正在呼叫 GCP 語音辨識 (可能需要幾分鐘)...")
    speech_client = speech.SpeechClient()
    audio_req = speech.RecognitionAudio(uri=gcs_uri)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.FLAC,
        language_code="zh-TW",
        enable_automatic_punctuation=True,  # 自動加上標點符號
    )
    
    # 發送請求並等待完成
    operation = speech_client.long_running_recognize(config=config, audio=audio_req)
    response = operation.result(timeout=1200)
    print("  ✅ 辨識完成")
    
    # 步驟 D: 組合逐字稿
    transcript_builder = []
    for result in response.results:
        transcript_builder.append(result.alternatives[0].transcript)
    full_text = "\n".join(transcript_builder)
    
    # 步驟 E: 儲存回 Databricks Volume 並清理暫存
    txt_filename = filename.replace('.m4a', '_gcp.txt')
    txt_path = os.path.join(OUTPUT_VOLUME, txt_filename)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(full_text)
    
    os.remove(flac_path)   # 刪除本地暫存 FLAC
    blob.delete()           # 辨識完順手把雲端音檔刪掉省空間
    print(f"  ✅ 結果已儲存至: {txt_filename} ({len(full_text)} 字)")

# 執行批次處理
for f_name in os.listdir(INPUT_VOLUME):
    if f_name.endswith('.m4a'):
        out_name = f_name.replace('.m4a', '_gcp.txt')
        if not os.path.exists(os.path.join(OUTPUT_VOLUME, out_name)):
            try:
                process_audio_pipeline(f_name)
            except Exception as e:
                print(f"  ❌ 處理失敗: {e}")
        else:
            print(f"⏭️ 已略過: {f_name}")

# COMMAND ----------

