# DiffSinger Voicebank Kit

把自己的歌聲錄音，做成能在 [OpenUtau](https://www.openutau.com/) 使用的 [DiffSinger](https://github.com/openvpi/DiffSinger) 聲庫。
這份指南一步一步帶你走完：錄音 → 切句 → 自動標歌詞 → 對齊 → 訓練 → 匯出 → 打包成 zip。

流程依照 OpenVPI 社群教學整理，並加上幾支小工具，省掉最花時間的手工步驟：

| 工具 | 做什麼 | 取代的手工步驟 |
|---|---|---|
| [`tools/denoise_songs.py`](tools/denoise_songs.py) | （選用）切句前降噪，不改變歌聲音量 | UVR、iZotope RX |
| [`tools/slice_songs.py`](tools/slice_songs.py) | 整首歌切成 5–15 秒的句子，用 limiter 統一響度到 -16 LUFS | Audition 響度匹配、AudioSlicer |
| [`tools/whisper_lab.py`](tools/whisper_lab.py) | 用 OpenAI Whisper 聽寫歌詞，再依字典轉成拼音或羅馬字 `.lab` | LyricFA、MinLabel 逐句打字 |
| [`tools/dataset_stats.py`](tools/dataset_stats.py) | 統計音域、音素和五十音覆蓋（五十音限日文），輸出 Markdown／網頁報告、SVG 和 CSV，看出該補錄什麼 | 自己寫程式統計、畫圖 |
| [`tools/second_asr.py`](tools/second_asr.py) | （選用）用本機的 SenseVoice 再聽寫一次，供下一支工具比對 | 逐句校對歌詞 |
| [`tools/clean_segments.py`](tools/clean_segments.py) | （選用）挑出重複、歌詞對不上、漏標的句子並搬走，不刪檔 | 逐句試聽篩選 |
| [`tools/make_configs.py`](tools/make_configs.py) | 從官方模板產生訓練設定，自動挑選測試集 | 手改 YAML |
| [`tools/package_bank.py`](tools/package_bank.py) | 組好 OpenUtau 聲庫資料夾、檢查完整性、壓成 zip | 手動複製和改設定 |

（另有 [`tools/make_dsdict.py`](tools/make_dsdict.py)：把 DiffSinger 字典轉成 OpenUtau 的 `dsdict.yaml`，打包時會自動呼叫。）

## 選擇你的指南

| 你的環境 | 指南 |
|---|---|
| Windows 電腦，有 NVIDIA 顯示卡 | [docs/guide-windows.md](docs/guide-windows.md)（PowerShell） |
| Linux 電腦或遠端 GPU 伺服器 | [docs/guide-linux.md](docs/guide-linux.md)（bash） |

兩份指南的步驟編號相同，內容只差在指令寫法和環境安裝。

## 需要準備什麼

| 項目 | 需求 |
|---|---|
| 顯示卡 | NVIDIA，**至少 8 GB 顯存**（建議 12 GB 以上）；RTX 50 系列也可以用 |
| 硬碟 | 約 20 GB（環境、模型、資料、checkpoint） |
| 錄音 | 乾聲，總長 **1 小時以上**（越多越好，音域越廣越好） |
| OpenAI API 金鑰 | Whisper 聽寫用，費用約 **每分鐘音訊 0.006 美元**（1 小時約 0.36 美元） |
| 時間 | 標註和對齊約 1 小時（大多是自動的）；訓練視顯示卡約 1–3 天 |

> ⚠ 使用 Whisper 時，你的錄音會上傳到 OpenAI。只上傳你有權使用的錄音。

## 名詞速查

| 名詞 | 意思 |
|---|---|
| **乾聲** | 沒有伴奏、混響、和聲的純人聲 |
| **.lab** | 每句歌詞的拼音或羅馬字，空格分隔，例如 `ka ze ga fu ku` |
| **強制對齊（HFA）** | 讓模型找出每個音素在音檔裡的開始和結束時間，輸出 TextGrid |
| **acoustic 模型** | 給定音素、音高，生成聲音（決定音色） |
| **variance 模型** | 預測每個音素的長度和音高曲線（決定唱法） |
| **checkpoint** | 訓練途中存下的模型，檔名帶步數，例如 `model_ckpt_steps_60000.ckpt` |
| **聲碼器（vocoder）** | 把模型輸出的頻譜轉成聲音；聲庫裡要內建一份 |

## 資料夾結構（兩份指南共用）

```
diffsinger-work/                 ← 工作根目錄，可用 DSVB_ROOT 環境變數改位置
├─ DiffSinger/  MakeDiffSinger/  GAME/  HubertFA/  audio-slicer/   ← 官方程式（git clone）
├─ autopipe/                     ← 這個 repo（工具在 autopipe/kit/tools/）
├─ venv_ds/  venv_hfa/  venv_game/                                 ← 三個 Python 環境（降噪另外用 venv_dn/）
└─ myvoice/                      ← 你的歌手資料，一個歌手一個資料夾
   ├─ recordings/                ← 原始整首錄音
   ├─ recordings_dn/             ← 降噪後的錄音（選用，denoise_songs.py 產生）
   ├─ segments/                  ← 切好的句子 + .lab
   ├─ TextGrid/                  ← 對齊結果
   ├─ stats/                     ← 統計圖表（選用，dataset_stats.py 產生）
   ├─ segments_suspect/、segments_removed/                       ← 清洗時搬出的句子（選用，clean_segments.py 產生）
   └─ raw/                       ← 訓練資料集（wavs/ + transcriptions.csv）
```

## 致謝

- [openvpi/DiffSinger](https://github.com/openvpi/DiffSinger)、[MakeDiffSinger](https://github.com/openvpi/MakeDiffSinger)、[GAME](https://github.com/openvpi/GAME)、[audio-slicer](https://github.com/openvpi/audio-slicer)、[vocoders](https://github.com/openvpi/vocoders)
- [wolfgitpr/HubertFA](https://github.com/wolfgitpr/HubertFA)
- [yxlllc/RMVPE](https://github.com/yxlllc/RMVPE)、[yxlllc/vocal-remover](https://github.com/yxlllc/vocal-remover)
- [OpenUtau](https://github.com/stakira/OpenUtau)

各模型和聲碼器有自己的授權條款，散布聲庫前請先閱讀（例如 `dsvocoder/` 裡的 NOTICE）。
