<p align="center">
  <img src="assets/logo.svg" alt="diffsinger-autopipe logo" width="120">
</p>

<h1 align="center">DiffSinger AutoPipe</h1>

<p align="center">
  <b>全自動切分與標註 SVS 訓練資料</b><br>
  從 Pro Tools 乾聲到 OpenUtau 聲庫，一條 pipeline 跑完
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/Windows%20%7C%20Linux-NVIDIA%20GPU-76B900?logo=nvidia&logoColor=white" alt="Windows | Linux, NVIDIA GPU">
  <img src="https://img.shields.io/badge/lyrics-zh%20%7C%20ja%20%7C%20en-8b5cf6" alt="歌詞語言：中文、日文、英文">
  <img src="https://img.shields.io/badge/DiffSinger-OpenVPI-6366f1" alt="DiffSinger">
  <img src="https://img.shields.io/badge/Whisper-auto%20lyrics-10a37f?logo=openai&logoColor=white" alt="Whisper 自動辨識歌詞">
  <img src="https://img.shields.io/badge/output-OpenUtau%20voicebank-f472b6" alt="輸出：OpenUtau 聲庫">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow" alt="License: MIT"></a>
</p>

![DiffSinger 聲庫製作工具：從乾聲錄音到 OpenUtau 聲庫的自動化流程](assets/hero.svg)

<p align="center">
  <a href="kit/docs/guide-windows.md"><img src="assets/btn-windows.svg" width="400" alt="Windows 指南：NVIDIA 顯示卡 · PowerShell"></a>
  &nbsp;
  <a href="kit/docs/guide-linux.md"><img src="assets/btn-linux.svg" width="400" alt="Linux 指南：本機或遠端 GPU 伺服器 · bash"></a>
</p>

> [!IMPORTANT]
> **全自動切分與標註 SVS（歌聲合成）訓練資料。** 以 DiffSinger 社群開發的多個套件為基礎，加入 Whisper 自動辨識歌詞，並把原本需要人工介入、或必須跳出流程另外操作的步驟改寫成 Python 工具。從 Pro Tools 匯出的原始乾聲開始，整條 pipeline 可以一路跑到把聲庫轉成 ONNX 並打包。

把自己的歌聲錄音做成 [OpenUtau](https://www.openutau.com/) 可以直接載入的 [DiffSinger](https://github.com/openvpi/DiffSinger) 聲庫。

## 這個 repo 可以做什麼

從整首歌的乾聲錄音開始，一路做到可以發布的聲庫 zip（括號內是選用步驟）：

```
錄音 →（降噪）→ 切句、統一響度 → 自動標歌詞(.lab) → 強制對齊(TextGrid) →（清洗、統計）→ 建資料集
     → 產生訓練設定 → 訓練 acoustic / variance 模型 → 匯出 ONNX → 打包成 OpenUtau 聲庫
```

最花時間的手工步驟（切音檔、逐句打歌詞、改 YAML、組聲庫資料夾）都換成了指令列工具。支援 **中文、日文、英文**，在 Windows 和 Linux 上都能跑，Linux 也包括遠端 GPU 伺服器。

## 提供的工具

| 工具 | 做什麼 | 取代的手工步驟 |
|---|---|---|
| `denoise_songs.py` | （選用）底噪明顯的錄音先降噪再切句，不改變歌聲音量 | UVR、iZotope RX |
| `slice_songs.py` | 把整首歌切成 5–15 秒的句子，以整首歌（或指定的錄音段落）為單位用 limiter 統一響度到 -16 LUFS，並回報破音；幾小時的長錄音也只需約 1 GB 記憶體 | Audition 響度匹配、AudioSlicer |
| `whisper_lab.py` | 用 OpenAI Whisper 聽寫歌詞，再依字典轉成拼音或羅馬字 `.lab`，有問題的句子會列在報告裡；結果有快取，重跑不用再付費 | LyricFA、MinLabel 逐句打字 |
| `dataset_stats.py` | 統計音域、音素和五十音覆蓋（五十音限日文），輸出 Markdown／網頁報告、SVG 和 CSV，看出該補錄什麼 | 自己寫程式統計、畫圖 |
| `second_asr.py` | （選用）用本機的 SenseVoice 再聽寫一次，不上傳錄音，供 `clean_segments.py` 比對 | 逐句校對歌詞 |
| `clean_segments.py` | （選用）對齊後挑出重複、歌詞對不上、漏標的句子並搬走，不刪檔 | 逐句試聽篩選 |
| `make_configs.py` | 從官方模板產生 acoustic / variance 訓練設定：自動挑測試集、合併資料裡沒出現的音素、依顯存調整批次大小、設定 finetune | 手改 YAML |
| `make_dsdict.py` | 把 DiffSinger 字典轉成 OpenUtau 的 `dsdict.yaml` | 手寫音素表 |
| `package_bank.py` | 把匯出的模型、聲碼器、圖片組成 OpenUtau 聲庫資料夾，檢查完整性，再壓成 zip | 手動複製檔案、改設定 |

## 資料夾

| 資料夾 | 內容 |
|---|---|
| [`kit/`](kit/) | 公開版新手工具包：上面的工具（`kit/tools/`），加上一步一步的 [Windows 指南](kit/docs/guide-windows.md) 和 [Linux 指南](kit/docs/guide-linux.md)。說明請看 [kit/README.md](kit/README.md) |
| `assets/` | README 用的圖片 |

## 從哪裡開始

第一次使用請先看 [kit/README.md](kit/README.md)，裡面有需要準備的東西（顯示卡、錄音長度、API 金鑰）和名詞速查。接著依你的環境選一份指南：

<p align="center">
  <a href="kit/docs/guide-windows.md"><img src="assets/btn-windows.svg" width="400" alt="Windows 指南：NVIDIA 顯示卡 · PowerShell"></a>
  &nbsp;
  <a href="kit/docs/guide-linux.md"><img src="assets/btn-linux.svg" width="400" alt="Linux 指南：本機或遠端 GPU 伺服器 · bash"></a>
</p>

## 致謝

這個專案建立在以下社群專案、模型與資料之上，感謝各位作者。

**DiffSinger 生態系（OpenVPI）**

| 專案 | 在流程中的用途 |
|---|---|
| [openvpi/DiffSinger](https://github.com/openvpi/DiffSinger) | acoustic / variance 模型訓練與 ONNX 匯出；內附的中、日、英字典 |
| [openvpi/MakeDiffSinger](https://github.com/openvpi/MakeDiffSinger) | 從 TextGrid 建立訓練資料集（`build_dataset`、`add_ph_num`） |
| [openvpi/GAME](https://github.com/openvpi/GAME) | 自動估計音符（MIDI） |
| [openvpi/audio-slicer](https://github.com/openvpi/audio-slicer) | 切句演算法（`slice_songs.py` 直接呼叫 `slicer2.py`） |
| [nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | 執行降噪模型（MIT 授權；模型由 aufr33 訓練） |
| [iver56/numpy-audio-limiter](https://github.com/iver56/numpy-audio-limiter) | 切句後的峰值限制（limiter，MIT 授權） |
| [openvpi/vocoders](https://github.com/openvpi/vocoders) | NSF-HiFiGAN 聲碼器（`pc_nsf_hifigan`） |

**對齊、音高與前處理**

| 專案 | 在流程中的用途 |
|---|---|
| [wolfgitpr/HubertFA](https://github.com/wolfgitpr/HubertFA) | 強制對齊，產生 TextGrid |
| [yxlllc/RMVPE](https://github.com/yxlllc/RMVPE) | 音高（F0）擷取 |
| [yxlllc/vocal-remover](https://github.com/yxlllc/vocal-remover) | 人聲分離 |

**歌詞辨識與文字轉換**

| 專案 | 在流程中的用途 |
|---|---|
| [OpenAI Whisper](https://github.com/openai/whisper)（`whisper-1` API） | 自動聽寫歌詞 |
| [mozillazg/python-pinyin](https://github.com/mozillazg/python-pinyin) | 中文漢字轉拼音 |
| [yichen0831/opencc-python](https://github.com/yichen0831/opencc-python) | 繁體轉簡體，讓多音字的拼音更準 |
| [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 第二套歌詞辨識（選用，本機執行） |
| [r9y9/pyopenjtalk](https://github.com/r9y9/pyopenjtalk)、[miurahr/pykakasi](https://github.com/miurahr/pykakasi) | 日文轉假名讀音 |

**字典資料**

| 資料 | 用途 |
|---|---|
| opencpop-extension（源自 [Opencpop](https://github.com/wenet-e2e/opencpop) 資料集的音素體系） | 中文字典 |
| `japanese_dict_full` | 日文字典 |
| ds_cmudict-07b（源自 [CMUdict](https://github.com/cmusphinx/cmudict)） | 英文字典 |

**聲庫平台**

| 專案 | 用途 |
|---|---|
| [stakira/OpenUtau](https://github.com/stakira/OpenUtau) | 聲庫載入與歌聲合成編輯器 |

各專案、模型、聲碼器與字典都有各自的授權條款，使用或散布聲庫前請先閱讀（例如聲庫 `dsvocoder/` 裡的 NOTICE）。

## 授權

本 repo 的程式碼與文件以 [MIT License](LICENSE) 釋出。

MIT 只涵蓋這個 repo 裡的內容。下載的官方程式、預訓練模型、聲碼器與字典，以及你用這套流程做出的聲庫，都不在這份授權範圍內，請依各自的條款使用；聲庫的授權由錄音者與聲庫作者自行決定。
