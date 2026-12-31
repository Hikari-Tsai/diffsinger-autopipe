# Linux／遠端 GPU 伺服器指南（bash）

這份指南從零開始：先安裝環境、設定 Whisper 金鑰，最後打包出 OpenUtau 聲庫。
範例歌手叫 `myvoice`，語言是日文（`ja`）；中文的差異會另外註明。步驟編號和 [Windows 指南](guide-windows.md) 相同。

如果是**遠端伺服器**：用 `ssh` 登入後照著做；訓練建議在 `tmux` 裡執行，斷線也不會中斷。最後把聲庫 zip 用 `scp` 下載回自己的電腦，再拖進 OpenUtau。

> 第一次做，建議先拿 5–10 句走完整個流程（見文末的「冒煙測試」），確認環境沒問題，再放入全部資料。

---

## 0. 一次性設定

### 0-1 先確認這些軟體

```bash
nvidia-smi; git --version; curl --version | head -1; unzip -v | head -1
```

- `nvidia-smi` 要能顯示顯示卡；看不到就要先安裝 NVIDIA 驅動（需要管理員）。
- 缺 git、curl 或 unzip 時，Ubuntu 用 `sudo apt install git curl unzip tmux` 安裝。沒有 sudo 權限的話，請伺服器管理員安裝。

安裝 uv（Python 環境管理工具，不需要 sudo）：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc && uv --version
```

### 0-2 工作資料夾（DSVB_ROOT）

```bash
echo 'export DSVB_ROOT=$HOME/diffsinger-work' >> ~/.bashrc && source ~/.bashrc && mkdir -p $DSVB_ROOT
```

### 0-3 Whisper 的 OpenAI API 金鑰

1. 到 [platform.openai.com](https://platform.openai.com/api-keys) 建立一組 API 金鑰，帳戶需要先儲值。
2. 把金鑰存進一個只有你能讀的檔案。執行下面這行，貼上金鑰後按 Enter，畫面不會顯示：

```bash
read -rs -p "OpenAI API key: " K && echo && umask 077 && printf 'export OPENAI_API_KEY=%s\n' "$K" > ~/.openai_env && unset K && echo 'source ~/.openai_env' >> ~/.bashrc && source ~/.openai_env
```

3. 確認讀得到：

```bash
[ -n "$OPENAI_API_KEY" ] && echo 已設定 || echo 未設定
```

> 共用伺服器上，其他人看不到 `~/.openai_env`（權限 600），但管理員看得到。金鑰不要寫進任何會上傳到 git 的檔案。

### 0-4 下載程式碼

```bash
cd $DSVB_ROOT
git clone https://github.com/openvpi/DiffSinger.git     && git -C DiffSinger checkout 17d8140
git clone https://github.com/openvpi/MakeDiffSinger.git && git -C MakeDiffSinger checkout 1edcd66
git clone https://github.com/openvpi/GAME.git           && git -C GAME checkout 69ba01d
git clone https://github.com/wolfgitpr/HubertFA.git     && git -C HubertFA checkout v0.0.6
git clone https://github.com/openvpi/audio-slicer.git
git clone https://github.com/Hikari-Tsai/diffsinger-autopipe.git autopipe
```

`checkout` 會把各工具固定在這份指南測試過的版本。

### 0-5 建立 Python 環境

總共要建三個環境，因為工具之間的套件版本互相衝突：

| 環境 | 用途 |
|---|---|
| `venv_ds` | DiffSinger 訓練、匯出，以及 MakeDiffSinger 的腳本 |
| `venv_hfa` | 切片、Whisper 標註、HFA 對齊 |
| `venv_game` | GAME 自動推音符 |

一律用 Python 3.10。

```bash
cd $DSVB_ROOT
uv venv venv_ds --python 3.10
uv pip install --python venv_ds/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python venv_ds/bin/python -r DiffSinger/requirements.txt onnxsim==0.6.5 lightning==2.3.3 numpy==1.26.4 librosa==0.9.2 onnxruntime textgrid soundfile pandas "setuptools<81"
```

```bash
cd $DSVB_ROOT
uv venv venv_hfa --python 3.10
uv pip install --python venv_hfa/bin/python click "librosa<0.10.0" matplotlib "numpy~=1.26.4" PyYAML tqdm "textgrid~=1.5" pandas onnx onnxsim onnxscript onnxruntime-gpu==1.19.0 "setuptools<81" openai pypinyin opencc-python-reimplemented pykakasi pyopenjtalk-plus pyloudnorm soundfile numpy-audio-limiter==0.2.0
```

```bash
cd $DSVB_ROOT
uv venv venv_game --python 3.10
uv pip install --python venv_game/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python venv_game/bin/python -r GAME/requirements.txt
```

- **onnxsim 一定要是 0.6.5**：新版會讓 acoustic 模型匯出失敗。
- **不要安裝** `MakeDiffSinger/variance-temp-solution/requirements.txt`：它會把 numpy 降到舊版，弄壞環境。
- HFA 用 onnxruntime-gpu（CUDA 12）。如果用不了 GPU，HFA 會自動改用 CPU，只是比較慢。

確認顯示卡可以使用：

```bash
$DSVB_ROOT/venv_ds/bin/python -c "import torch;print(torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"
```

### 0-6 下載預訓練模型

| 檔案 | 用途 | 大小 |
|---|---|---|
| RMVPE | 從錄音抽取音高 | 341 MB |
| VR（hnsep） | 分離諧波和氣聲 | 55 MB |
| pc_nsf_hifigan 2025.02（.zip 與 .oudep） | 聲碼器：.zip 給訓練時試聽，.oudep 打包進聲庫 | 各 53 MB |
| GAME-1.0-large | 自動推音符 | 366 MB |
| HFA v0.0.6 | 強制對齊 | 257 MB |

```bash
cd $DSVB_ROOT && mkdir -p downloads DiffSinger/checkpoints/rmvpe HubertFA/models/hfa_v0.0.6 && cd downloads
curl -L -o rmvpe.zip https://github.com/yxlllc/RMVPE/releases/download/230917/rmvpe.zip
curl -L -o hnsep.zip https://github.com/yxlllc/vocal-remover/releases/download/hnsep_240512/hnsep_240512.zip
curl -L -o pc_nsf.zip https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip
curl -L -O https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep
curl -L -o game.zip https://github.com/openvpi/GAME/releases/download/v1.0.0/GAME-1.0-large.zip
curl -L -o hfa.zip https://github.com/wolfgitpr/HubertFA/releases/download/v0.0.6/1218_hfa_model.zip
```

```bash
cd $DSVB_ROOT
unzip -o downloads/rmvpe.zip -d DiffSinger/checkpoints/rmvpe
unzip -o downloads/hnsep.zip -d DiffSinger/checkpoints
unzip -o downloads/pc_nsf.zip -d DiffSinger/checkpoints
unzip -o downloads/game.zip -d GAME
unzip -o downloads/hfa.zip -d HubertFA/models/hfa_v0.0.6
ls DiffSinger/checkpoints/rmvpe/model.pt DiffSinger/checkpoints/vr/model.pt DiffSinger/checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt GAME/GAME-1.0-large/model.pt HubertFA/models/hfa_v0.0.6/1218_hfa_model/model.onnx
```

最後一行要列出 5 個檔案，沒有 `No such file`。

### 0-7 每次登入都先執行

這一段設定接下來每個步驟會用到的變數。**換歌手、語言或顯示卡時，只要改前兩行**。

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
export GPU=0
export SPK=myvoice LNG=ja VER=v1
export R=$DSVB_ROOT DS=$DSVB_ROOT/DiffSinger MDS=$DSVB_ROOT/MakeDiffSinger GAME=$DSVB_ROOT/GAME HFA=$DSVB_ROOT/HubertFA KIT=$DSVB_ROOT/autopipe/kit/tools
export DATA=$R/$SPK DICT=$DS/dictionaries/dictionary-ja.txt
export DSPY=$R/venv_ds/bin/python HPY=$R/venv_hfa/bin/python GPY=$R/venv_game/bin/python
export CUDA_VISIBLE_DEVICES=$GPU
```

- 第一行列出每張顯示卡的使用量。共用伺服器上，`GPU=` 要選一張**沒人在用**的（memory.used 接近 0）。
- **中文**：`LNG=zh`，`DICT=$DS/dictionaries/opencpop-extension.txt`。

---

## 1. 錄音和檢查

**錄音要點**：
- 只錄乾聲：不要伴奏、混響、和聲
- 保留呼吸聲；頭尾各留 1 秒以上的靜音
- 一首歌一個檔，一個檔只唱一種語言
- 44.1 kHz 以上（建議 48 kHz / 24 bit），不能爆音（削波）
- 音域越廣越好：模型唱不出沒錄過的高音或低音
- 檔名只用英文、數字、底線

上傳錄音到伺服器（在**自己的電腦**上執行，`your-server` 換成你的 ssh 主機名稱）：

```bash
scp *.wav your-server:diffsinger-work/myvoice/recordings/
```

在伺服器上檢查：

```bash
mkdir -p $DATA/recordings && cd $DATA/recordings
for f in *; do n=$(echo "$f" | sed 's/[^A-Za-z0-9._-]/_/g'); [ "$f" != "$n" ] && mv -- "$f" "$n"; done
$HPY -c "import sys,glob,soundfile as sf,numpy as np;[print(f'{f[-30:]:30s} {sf.info(f).samplerate}Hz {sf.info(f).duration/60:5.1f}min peak={np.abs(sf.read(f)[0]).max():.3f}') for f in glob.glob(sys.argv[1]+'/*.wav')]" $DATA/recordings
```

第二行會把檔名裡的特殊字元換成底線。`peak` 接近 `1.000` 表示可能爆音了，建議重錄那一首。

## 1-2 降噪（選用，底噪明顯時才做）

錄音有冷氣聲、電流聲、嘶嘶聲時，先降噪再切句。錄音乾淨就跳過，因為降噪多少會動到換氣聲和高頻。

第一次要多建一個環境（套件版本和其他環境衝突）：

```bash
cd $DSVB_ROOT
uv venv venv_dn --python 3.10
uv pip install --python venv_dn/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python venv_dn/bin/python "audio-separator[gpu]==0.49.2" imageio-ffmpeg soundfile
export DNPY=$R/venv_dn/bin/python
```

```bash
$DNPY $KIT/denoise_songs.py $DATA/recordings $DATA/recordings_dn
```

- 模型是 aufr33 的 Mel-Band RoFormer 降噪（aggressive 版），透過 [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) 執行；第一次會自動下載約 1 GB，顯示卡約需 2 GB 顯存。
- 不建議用 DeepFilterNet 這類語音降噪：它們會把一部分歌聲當成噪音吃掉。
- 原檔不會被改動。每首的底噪變化寫在 `recordings_dn/denoise_report.csv`；`sung_change_db`（歌聲音量變化）應該接近 0，超過 1 dB 的要聽一下。
- 接著第 2 步改用降噪後的資料夾：

```bash
$HPY $KIT/slice_songs.py $DATA/recordings_dn $DATA/segments --target_lufs -16
```

## 2. 切句和統一響度

```bash
$HPY $KIT/slice_songs.py $DATA/recordings $DATA/segments --target_lufs -16
column -s, -t < $DATA/segments/slice_report.csv | head -30
```

- 產出 `$DATA/segments/<歌名>_001.wav`…，每句 5–15 秒。
- 整首歌用同一個增益調到目標響度（預設 -16 LUFS），歌曲內部的強弱變化會保留；放大後超過 -1 dBFS 的瞬間峰值由 limiter 壓住，不會爆音。
- 輸出會列出 limiter 動到幾句。如果很多句被壓超過 6 dB（`slice_report.csv` 的 `limited_db` 欄），建議改用較低的目標，例如 `--target_lufs -20`。不想用 limiter 就加 `--no_limiter`，但只要有一個很大的峰值，整首歌就可能遠低於目標響度。
- 一個檔接了好幾段不同時間錄的歌（底噪忽然變大或變小）時，用 `--gain_sections 檔名=N` 指定從第幾句開始是另一段錄音（從 0 數，逗號可接多個），每段會各自調增益；只是唱得比較輕的歌不要用，否則會失去強弱。
- 超過約 10 分鐘的錄音會自動在安靜處分段處理，幾小時的長檔也只需要約 1 GB 記憶體；檔名會變成 `<歌名>_p01_000.wav`。
- 幾乎無聲的段落（低於 -55 LUFS）會自動捨棄，避免 Whisper 幻聽。
- 以後同一個歌手補錄的資料，`--target_lufs` 要用同一個值。
- **聽一下切好的段落**（可以下載回自己的電腦聽）：講話、咳嗽、唱錯的段落，移到別的資料夾。

## 3. Whisper 自動標歌詞，產生 .lab

`whisper_lab.py` 會把每句送到 OpenAI Whisper 聽寫歌詞，再依字典轉成拼音或羅馬字：

| 語言 | 轉換方式 |
|---|---|
| 日文 | 讀音轉成羅馬字，例如 `ka ze ga` |
| 中文 | 轉成無聲調拼音，ü 寫成 v，例如 `lv` |

辨識結果會存在 `segments/.whisper/`，之後重跑不會重複扣款。

```bash
$HPY $KIT/whisper_lab.py $DATA/segments --lang $LNG --dict $LNG=$DICT --ja_sokuon drop --dry_run
$HPY $KIT/whisper_lab.py $DATA/segments --lang $LNG --dict $LNG=$DICT --ja_sokuon drop --limit 10
$HPY $KIT/whisper_lab.py $DATA/segments --lang $LNG --dict $LNG=$DICT --ja_sokuon drop
```

依序是：
1. `--dry_run`：只顯示段數、總分鐘數和預估費用，不會上傳。
2. `--limit 10`：先試 10 段，用 `cat $DATA/segments/*.lab | head` 看看內容合不合理。
3. 全部跑完。中斷後再執行一次，會從沒做完的段落繼續。

`--ja_sokuon drop`：日文的促音っ不另外標，因為 HFA v0.0.6 不認得 `cl`。**中文不要加這個參數**。

查看沒有通過的段落：

```bash
grep -v ',ok,' $DATA/segments/whisper_lab_report.csv
```

| status | 意思 | 處理方式 |
|---|---|---|
| `junk` | Whisper 幻聽，例如「謝謝觀看」「字幕」 | 刪掉這段 wav |
| `empty` | 聽不出歌詞 | 刪掉，或自己寫 `.lab` |
| `review` | 有數字、英文或字典裡沒有的音 | 自己寫 `.lab`（同檔名，內容是空格分隔的音節），或刪掉 |

- 只有乾淨的句子才會產生 `.lab`；沒有 `.lab` 的段落不會進入訓練。
- 歌詞有幾個字聽錯通常沒關係：模型學的是「這個音怎麼唱」，不是歌詞本身。
- 換字典後要重新轉換時，加 `--offline --overwrite`，不會再呼叫 API。

## 4. 資料檢查

```bash
cd $MDS/acoustic_forced_alignment
$DSPY validate_lengths.py --dir $DATA/segments
$DSPY validate_labels.py --dir $DATA/segments --dictionary $DICT
```

- `validate_lengths.py` 列出太短或太長的段落。
- `validate_labels.py` 檢查每個 `.lab` 的音節都在字典裡，並畫出每個音素出現的次數。**出現少於 5 次的音素**，建議補錄含有那個音的歌。

## 5. 強制對齊（HFA）

```bash
mkdir -p $DATA/segments_nolab
for w in $DATA/segments/*.wav; do [ -f "${w%.wav}.lab" ] || mv "$w" $DATA/segments_nolab/; done
cd $HFA && $HPY onnx_infer.py -m models/hfa_v0.0.6/1218_hfa_model/model.onnx -wf $DATA/segments -l $LNG -d $DICT
mv $DATA/segments/TextGrid $DATA/TextGrid
```

- 前兩行：把沒有 `.lab` 的音檔移開，否則後面建資料集時會出錯。
- 第三行：HFA 對齊，會自動標出換氣聲（AP）。
- 第四行：把結果移到 `$DATA/TextGrid/`，每段一個 `.TextGrid` 檔。

### 5-1 看音域、音素和五十音的分布（選用）

```bash
$DSPY $KIT/dataset_stats.py $DATA --lang $LNG --dict $DICT
```

用瀏覽器打開 `$DATA/stats/report.html`，會看到三張圖：

- **音域分布**：每個音高唱了幾秒，由低到高。兩端標「不到 20 秒」的音高資料很少，模型在那裡可能不穩。
- **音素分布**：字典裡每個音素出現幾次，不到 50 次的用藍色標出。
- **五十音覆蓋**：每個假名出現幾次，沒唱到的用深藍色標出（只有日文）。

同一個資料夾裡還有單獨的 SVG 圖檔和 CSV 數字，以及內容相同的 `report.md`：把它和三個 SVG、CSV 一起放上 GitHub，就能直接在網頁上看圖。第一次執行要用顯示卡擷取音高；結果有快取，之後重跑只處理新增或改過的音檔。只想看音素和五十音，加上 `--no_pitch`，幾秒就好。

### 5-2 自動挑出有問題的句子（選用）

對齊之後，可以自動找出會影響訓練的句子：

```bash
$HPY $KIT/clean_segments.py $DATA --lang $LNG --dict $DICT
```

先看列出的數量和 `$DATA/analysis/selection.csv`（每句的判定和原因）。沒問題再加 `--write`，才會真的搬走檔案：

```bash
$HPY $KIT/clean_segments.py $DATA --lang $LNG --dict $DICT --write
```

| 原因 | 意思 | 搬到 |
|---|---|---|
| `duplicate` | 同一段錄音出現兩次（同一首歌重複唱不算） | `segments_removed/` |
| `crushed` | 超過 25% 的音素短於 20 毫秒，歌詞和聲音對不上 | `segments_suspect/` |
| `unlabelled singing` | 超過 35% 的歌聲沒有對到音素，歌詞漏字 | `segments_suspect/` |
| `lyric mismatch` | 和第二套辨識的結果差超過一半，而且音素有被擠壓 | `segments_suspect/` |

- 檔案只會搬走，不會刪除。`segments_suspect/` 裡的句子有些其實是好的：聽過、改好 `.lab` 後，移回 `segments/` 重新對齊就能用。
- `unlabelled singing` 要用到 5-1 擷取的音高，所以先跑 5-1；搬完後再跑一次 5-1，統計才會是最新的。
- `lyric mismatch` 需要第二套辨識的結果。SenseVoice 在自己的電腦上用 CPU 執行，不會上傳錄音，模型約 230 MB，第一次會自動下載：

```bash
uv pip install --python $HPY sherpa-onnx
$HPY $KIT/second_asr.py $DATA/segments $DATA/second_asr.csv --lang $LNG
```

然後在上面的指令加上 `--second $DATA/second_asr.csv`。

## 6. 建立訓練資料集

```bash
cd $MDS/acoustic_forced_alignment
$DSPY build_dataset.py --wavs $DATA/segments --tg $DATA/TextGrid --dataset $DATA/raw --skip_silence_insertion
```

產出 `$DATA/raw/wavs/` 和 `$DATA/raw/transcriptions.csv`。之後不要手動替換裡面的檔案；要修改就回到前面的步驟，重新建立。

## 7. 標音符（給 variance 模型用）

```bash
cp $DATA/raw/transcriptions.csv $DATA/raw/transcriptions.acoustic.bak.csv
cd $MDS/variance-temp-solution && $DSPY add_ph_num.py $DATA/raw/transcriptions.csv --dictionary $DICT
cd $GAME && $GPY infer.py align $DATA/raw/transcriptions.csv -m $GAME/GAME-1.0-large/model.pt --save-path $DATA/raw/transcriptions-midi.csv
head -1 $DATA/raw/transcriptions-midi.csv
```

最後一行要包含 `note_seq` 和 `note_dur`，確認後再取代原檔：

```bash
mv $DATA/raw/transcriptions-midi.csv $DATA/raw/transcriptions.csv
```

## 8. 產生訓練設定

```bash
cd $DS && $DSPY $KIT/make_configs.py --spk $SPK --lang $LNG --raw $DATA/raw --dict $DICT --vram 24
```

- `--vram`：填這張顯示卡的顯存 GB 數（0-7 第一行看得到）。24 GB 以上用模板的預設批次大小；低於 24 GB 會自動按比例縮小。
- 會自動挑大約 10 句當**測試集**，每份錄音各取一句中音、一句高音。測試集不參與訓練，而是用來在 TensorBoard 試聽、比較模型進步了多少。
- 如果出現「`N phonemes never occur in your data and are merged into similar ones`」：代表字典裡有些音素（例如日文的 `ky`、`gw`、`v`、促音 `cl`）在你的錄音裡一次都沒出現。DiffSinger 遇到這種情況會拒絕訓練，所以程式會把它們併到發音最接近的音素（例如 `ky` 併進 `k`）。聲庫還是唱得出這些音，只是比較不準；之後補錄含有這些音的歌，效果會更好。
- 產出 `configs/config_acoustic_myvoice.yaml` 和 `configs/config_variance_myvoice.yaml`。

## 9. 預處理和訓練

先把資料預處理成訓練用的格式：

```bash
cd $DS && mkdir -p logs
$DSPY scripts/binarize.py --config configs/config_acoustic_$SPK.yaml
$DSPY scripts/binarize.py --config configs/config_variance_$SPK.yaml
```

在背景訓練，登出也不會中斷：

```bash
cd $DS && nohup $DSPY scripts/train.py --config configs/config_variance_$SPK.yaml --exp_name ${SPK}_variance_$VER --reset > logs/${SPK}_variance_$VER.log 2>&1 &
```

```bash
cd $DS && nohup $DSPY scripts/train.py --config configs/config_acoustic_$SPK.yaml --exp_name ${SPK}_acoustic_$VER --reset > logs/${SPK}_acoustic_$VER.log 2>&1 &
```

- **只有一張空閒的顯示卡**：等 variance 跑完再開 acoustic。
- **有兩張空閒的卡**：第二行前面先換卡，例如 `export CUDA_VISIBLE_DEVICES=1`，兩個模型可以同時訓練。
- 看進度：`tail -c 2000 $DS/logs/${SPK}_acoustic_$VER.log | tr '\r' '\n' | tail -2`，會看到 `steps=` 和 loss。
- **中斷了怎麼辦**：同一行指令**拿掉 `--reset`** 再執行，會從最近存的 checkpoint 接著訓練。
- 停止訓練：`pkill -f "exp_name ${SPK}_acoustic_$VER"`。
- 出現 `CUDA out of memory`：重跑第 8 步時把 `--vram` 填小一點。

**看訓練進度（TensorBoard）**：

1. 在伺服器上啟動 TensorBoard：

```bash
nohup $R/venv_ds/bin/tensorboard --logdir $DS/checkpoints --port 6006 > /dev/null 2>&1 &
```

2. 在**自己的電腦**上開 ssh 通道：

```bash
ssh -N -L 6006:localhost:6006 your-server
```

3. 用瀏覽器打開 http://localhost:6006

**什麼時候可以停**：
- acoustic 主要用聽的。在 AUDIO 分頁比較 `diff_*`（模型合成）和 `gt_*`（原音）；兩者很接近、幾乎沒有電音，就可以停了。
- loss 曲線會上下跳動是正常的，不要只看數字。
- variance 看 IMAGES 分頁的音高圖，預測線貼近原音的線就可以了。

## 10. 匯出 ONNX

```bash
cd $DS
$DSPY scripts/export.py acoustic --exp ${SPK}_acoustic_$VER --out exports/${SPK}_${VER}_acoustic
$DSPY scripts/export.py variance --exp ${SPK}_variance_$VER --out exports/${SPK}_${VER}_variance
```

預設使用最新的 checkpoint。要用特定步數時加 `--ckpt 60000`（數字要是 `checkpoints/<名稱>/` 裡真的存在的步數）。

## 11. 打包成 OpenUtau 聲庫

```bash
cd $DS && $DSPY $KIT/package_bank.py --acoustic exports/${SPK}_${VER}_acoustic --variance exports/${SPK}_${VER}_variance --vocoder $R/downloads/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.oudep --lang $LNG --name ${SPK}_$VER --singer MyVoice --author "你的名字" --version $VER
```

- `--singer`：OpenUtau 裡顯示的名字。
- 選用：`--image icon.jpg` 是頭像（正方形）；`--portrait body.png` 是顯示在鋼琴卷簾後面的立繪。
- 程式會檢查聲庫裡的設定都對得上，看到 `problems: none` 才會產生 zip。

把 zip 下載回自己的電腦（在**自己的電腦**上執行）：

```bash
scp your-server:diffsinger-work/DiffSinger/OpenUtau_Package/myvoice_v1.zip .
```

## 12. 在 OpenUtau 試唱

1. 把 zip 拖進 OpenUtau 的視窗，依提示安裝。
2. 新增一條軌道，歌手選 `MyVoice`。音素器會自動選好：日文是 `DIFFS JA`，中文是 `DIFFS ZH`。
3. 畫幾個音符、輸入歌詞，按播放試聽。

---

## 冒煙測試（第一次建議先做）

只用 5–10 句、訓練 200 步，就能很快走完 2→11，確認環境沒有問題：

1. 第 3 步加 `--limit 10`。
2. 第 8 步加 `--max_updates 200 --n_test 3`。
3. 第 9 步不要用 nohup，直接在前景執行，跑到 200 步會自動結束。
4. 第 10、11 步照常執行。

這樣做出來的聲庫幾乎發不出聲音是正常的，重點是每一步都沒有報錯。確認完後，刪掉測試產物，再用全部資料重新做：

```bash
rm -rf $DATA/raw $DS/data/${SPK}_* $DS/checkpoints/${SPK}_*
```

## 補錄資料後再訓練（finetune）

已經有一版模型、又補錄了新資料（例如更多高音）時，不必從頭訓練，可以接著舊模型繼續：

1. 新錄音照第 1–7 步做成另一個資料集，例如 `$R/${SPK}_new/raw`。
2. 把新資料的 `wavs/*.wav` 複製到 `$DATA/raw/wavs/`。
3. 把兩份 csv 合併：

```bash
$DSPY -c "import pandas as pd,sys;a=pd.read_csv(sys.argv[1]);b=pd.read_csv(sys.argv[2]);assert not set(a.name)&set(b.name),'duplicate names';pd.concat([a,b]).to_csv(sys.argv[1],index=False)" $DATA/raw/transcriptions.csv $R/${SPK}_new/raw/transcriptions.csv
```

4. 第 8 步加上 `--finetune_acoustic checkpoints/${SPK}_acoustic_v1/model_ckpt_steps_<步數>.ckpt --finetune_variance checkpoints/${SPK}_variance_v1/model_ckpt_steps_<步數>.ckpt --max_updates 60000`。
5. 把 `VER` 改成 `v2`，從第 9 步繼續。

## 常見問題

| 症狀 | 處理方式 |
|---|---|
| `OPENAI_API_KEY is not set` | 執行 `source ~/.openai_env`，或重新登入 |
| `torch.cuda.is_available()` 是 `False` | 驅動太舊（RTX 50 系列要 570 版以上），或 `CUDA_VISIBLE_DEVICES` 指到不存在的卡 |
| `No module named pkg_resources`（HFA） | `uv pip install --python $R/venv_hfa/bin/python "setuptools<81"` |
| HFA 出現 `KeyError: 'ja/cl'` | 第 3 步沒有加 `--ja_sokuon drop`。補上 `--offline --overwrite` 重轉，不會再扣款 |
| `build_dataset` 找不到 TextGrid | 第 5 步沒有先移走沒有 `.lab` 的音檔 |
| `CUDA out of memory` | 第 8 步把 `--vram` 填小一點；或那張卡上有其他人的程式在跑，換一張 |
| 匯出時出現 `merge_models` 或 `removed_nodes` 錯誤 | onnxsim 不是 0.6.5：`uv pip install --python $R/venv_ds/bin/python onnxsim==0.6.5` |
| finetune 時出現 `size mismatch … 256 vs 384` | 舊模型是用不同 `hidden_size` 訓練的，第 8 步加 `--hidden_size 256` |
| 登出後訓練停了 | 用 `nohup … &` 或在 `tmux` 裡執行 |
| 預處理出現 `phonemes are not covered in transcriptions` | 設定檔不是用第 8 步的 `make_configs.py` 產生的。重新跑第 8 步，它會自動合併資料裡沒出現的音素 |
| 訓練時出現 `training_step must return a Tensor` | variance 設定的 `predict_dur` 和 `predict_pitch` 都是 false（官方模板的預設值）。重新跑第 8 步 |
