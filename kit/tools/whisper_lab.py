"""Sliced singing segments -> Whisper API lyrics -> dictionary syllables -> .lab (DiffSinger step 3).

Replaces LyricFA + MinLabel in the OpenVPI tutorial. For every <name>.wav it writes, next to it:
  <name>.json  MinLabel format {"lab", "lab_without_tone", "raw_text"}; open the folder in
               MinLabel to fix anything listed in the report
  <name>.lab   space-separated syllables, every one in the dictionary, no SP/AP (HFA adds
               those). Written only when the line is clean; otherwise see the report.
  whisper_lab_report.csv  name, lang, status, raw_text, lab, problems (one row per wav)

Language per file: a parent folder named zh / ja / en (segments/zh/*.wav ...) wins, then
--lang; with --lang auto the language Whisper detects is used.
  zh  hanzi -> simplified (opencc) -> toneless pinyin (pypinyin; ü written v: lv, lve, nv) -> opencpop-extension
  ja  text -> kana reading (pyopenjtalk, else pykakasi) -> mora romaji (ka shi tsu, っ=cl,
      ん=n, ー repeats the vowel) -> japanese_dict_full
  en  lower-case words -> ds_cmudict-07b (the dictionary maps words to phonemes)

Whisper: OpenAI API, whisper-1, temperature 0, NO prompt (any prompt makes it invent subtitle
credits on songs). The key is read from OPENAI_API_KEY (set it as an environment variable, see the guide) and
never written anywhere. Responses are cached in <wav dir>/.whisper/<name>.json, so re-running
(e.g. after a dictionary change, or with --offline) costs nothing.
Sending audio to the API uploads it to OpenAI: only use recordings cleared for that.

  python whisper_lab.py ~/diffsinger-work/myvoice/segments --lang zh --dry_run      # count + cost estimate
  python whisper_lab.py ~/diffsinger-work/myvoice/segments --lang zh --limit 10     # pilot
  python whisper_lab.py ~/diffsinger-work/myvoice/segments --lang zh                # everything left
  python whisper_lab.py ~/diffsinger-work/myvoice/segments --offline                # re-convert from cache

Requires: openai, soundfile, pypinyin and opencc-python-reimplemented (zh), pyopenjtalk or pykakasi (ja).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path

LANGS = ("zh", "ja", "en")
WHISPER_LANG = {"chinese": "zh", "japanese": "ja", "english": "en", "zh": "zh", "ja": "ja", "en": "en"}
ROOT = Path(os.environ.get("DSVB_ROOT", Path.home() / "diffsinger-work"))  # work folder; override with DSVB_ROOT
HFA_MODEL = ROOT / "HubertFA/models/hfa_v0.0.6/1218_hfa_model"
DEFAULT_DICTS = {
    "zh": HFA_MODEL / "opencpop-extension.txt",
    "ja": HFA_MODEL / "japanese_dict_full.txt",
    "en": HFA_MODEL / "ds_cmudict-07b.txt",
}
PRICE_PER_MIN = 0.006  # whisper-1, USD

# Whisper hallucinations on singing: never part of a lyric.
JUNK = re.compile(
    r"字幕|不吝|訂閱|订阅|明鏡|明镜|Amara|(感謝|感谢|謝謝|谢谢)(觀看|观看|收看)|【.*】"
    r"|未經許可|未经许可|不得翻唱|翻录或使用|翻錄或使用|录音棚|錄音棚|李宗盛|攝影師|摄影师"
    r"|优优独播|優優獨播|YoYo|Dubbing|DubDub|母带|母帶|混音|製作人|制作人|作詞|作词|作曲|編曲|编曲"
    r"|監製|监制|ご視聴|チャンネル登録|Thanks? for watching|subscribe", re.I)
REPEAT = re.compile(r"(?P<c>.)(?P=c){11,}|(?P<w>\S{1,4})(?: ?(?P=w)){7,}")


# ---------------------------------------------------------------- dictionary
def load_dict(path: Path) -> set[str]:
    words = set()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            words.add(re.split(r"\s+", line, maxsplit=1)[0])
    return words - {"SP", "AP", "EP"}


# ---------------------------------------------------------------- zh
ZH_DIGIT = "零一二三四五六七八九"


def num_to_zh(s: str) -> str:
    """1-4 digit integers as numbers (15 十五, 105 一百零五); longer or 0-led ones digit by digit.
    Numbers in lyrics are rare and ambiguous (2024 / 520): such lines are worth a listen."""
    if len(s) > 4 or (len(s) > 1 and s[0] == "0"):
        return "".join(ZH_DIGIT[int(c)] for c in s)
    n = int(s)
    if n < 10:
        return ZH_DIGIT[n]
    parts: list[str] = []
    zero = False
    for v, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = n // v % 10
        if d:
            if zero:
                parts.append("零")
            parts.append(("" if d == 1 and unit == "十" and not parts else ZH_DIGIT[d]) + unit)
            zero = False
        elif parts:
            zero = True
    return "".join(parts)


_T2S = None


def to_simplified(text: str) -> str:
    """Whisper mixes traditional and simplified; pypinyin reads words like 彈琴 / 延長 right only in simplified."""
    global _T2S
    if _T2S is None:
        try:
            from opencc import OpenCC
            _T2S = OpenCC("t2s").convert
        except ImportError:
            print("warning: opencc-python-reimplemented is not installed, some characters in traditional "
                  "text get the wrong reading", file=sys.stderr)
            _T2S = str
    return _T2S(text)


def g2p_zh(text: str, vocab: set[str]) -> tuple[list[str], list[str]]:
    from pypinyin import Style, lazy_pinyin

    text = to_simplified(text)
    text = re.sub(r"\d+", lambda m: num_to_zh(m.group()), text)
    syl, bad = [], []
    for tok in re.findall(r"[㐀-鿿豈-﫿]+|[A-Za-z']+", text):
        if re.match(r"[A-Za-z]", tok):
            bad.append(tok)  # English inside Chinese lyrics: cannot be written in pinyin
            continue
        for p in lazy_pinyin(tok, style=Style.NORMAL, v_to_u=False, errors="ignore"):
            p = p.replace("ü", "v")
            syl.append(p)  # unknown ones stay in place so MinLabel shows where the problem is
            if p not in vocab:
                bad.append(p)
    return syl, bad


# ---------------------------------------------------------------- ja
_KANA = {
    **dict(zip("あいうえお", "a i u e o".split())),
    **dict(zip("かきくけこ", "ka ki ku ke ko".split())), **dict(zip("がぎぐげご", "ga gi gu ge go".split())),
    **dict(zip("さしすせそ", "sa shi su se so".split())), **dict(zip("ざじずぜぞ", "za ji zu ze zo".split())),
    **dict(zip("たちつてと", "ta chi tsu te to".split())), **dict(zip("だぢづでど", "da ji zu de do".split())),
    **dict(zip("なにぬねの", "na ni nu ne no".split())),
    **dict(zip("はひふへほ", "ha hi fu he ho".split())), **dict(zip("ばびぶべぼ", "ba bi bu be bo".split())),
    **dict(zip("ぱぴぷぺぽ", "pa pi pu pe po".split())),
    **dict(zip("まみむめも", "ma mi mu me mo".split())),
    **dict(zip("やゆよ", "ya yu yo".split())),
    **dict(zip("らりるれろ", "ra ri ru re ro".split())),
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "o", "ん": "n", "ゔ": "vu",
    **dict(zip("ぁぃぅぇぉゃゅょゎ", "a i u e o ya yu yo wa".split())),
}
_YOON = {"ゃ": "a", "ゅ": "u", "ょ": "o", "ぇ": "e", "ぃ": "i"}
_YOON_HEAD = {"き": "ky", "ぎ": "gy", "し": "sh", "じ": "j", "ち": "ch", "ぢ": "j", "に": "ny", "ひ": "hy",
              "び": "by", "ぴ": "py", "み": "my", "り": "ry", "て": "ty", "で": "dy"}
_SMALL_V = {"ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o"}
_V_HEAD = {"ふ": "f", "ゔ": "v", "つ": "ts", "う": "w", "く": "kw", "ぐ": "gw"}
_SPECIAL = {"てぃ": "ti", "でぃ": "di", "とぅ": "tu", "どぅ": "du", "いぇ": "ye", "すぃ": "si", "ずぃ": "zi"}


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def kana_reading(text: str) -> str:
    try:  # pronunciation reading: は(particle)→ワ, を→オ, 東京→トーキョー
        import pyopenjtalk
        return kata_to_hira(pyopenjtalk.g2p(text, kana=True))
    except ImportError:
        import pykakasi
        return "".join(t["hira"] for t in pykakasi.kakasi().convert(text))


JA_SOKUON = "cl"  # set by --ja_sokuon; "drop" writes なって as "na te" (use it when your dictionary / old labs have no cl)


def g2p_ja(text: str, vocab: set[str]) -> tuple[list[str], list[str]]:
    bad = re.findall(r"[A-Za-z]+", text)
    kana = kana_reading(re.sub(r"[A-Za-z]+", " ", text))
    syl: list[str] = []
    i = 0
    while i < len(kana):
        c, nxt = kana[i], kana[i + 1] if i + 1 < len(kana) else ""
        if c + nxt in _SPECIAL:
            r, i = _SPECIAL[c + nxt], i + 2
        elif nxt in _YOON and c in _YOON_HEAD:
            r, i = _YOON_HEAD[c] + _YOON[nxt], i + 2
        elif nxt in _SMALL_V and c in _V_HEAD:
            r, i = _V_HEAD[c] + _SMALL_V[nxt], i + 2
        elif c == "っ":
            i += 1
            if JA_SOKUON == "drop":
                continue
            r = "cl"
        elif c == "ー":
            i += 1
            if syl and syl[-1][-1] in "aiueo":
                syl.append(syl[-1][-1])
            continue
        elif c in _KANA:
            r, i = _KANA[c], i + 1
        else:  # punctuation, spaces, kanji pyopenjtalk could not read
            if not (c.isspace() or unicodedata.category(c).startswith(("P", "S"))):
                bad.append(c)
            i += 1
            continue
        syl.append(r)
        if r not in vocab:
            bad.append(r)
    return syl, bad


# ---------------------------------------------------------------- en
def g2p_en(text: str, vocab: set[str]) -> tuple[list[str], list[str]]:
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower().replace("’", "'"))
    return words, [w for w in words if w not in vocab]


G2P = {"zh": g2p_zh, "ja": g2p_ja, "en": g2p_en}


# ---------------------------------------------------------------- whisper
def transcribe(client, wav: Path, lang: str | None) -> dict:
    params = dict(model="whisper-1", response_format="verbose_json", temperature=0)
    if lang:
        params["language"] = lang
    for attempt in range(5):
        try:
            with open(wav, "rb") as f:
                resp = client.audio.transcriptions.create(file=f, **params)
            return {"params": params, "response": resp.model_dump(),
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        except Exception as e:  # rate limit / 5xx: back off
            status = getattr(e, "status_code", None)
            if status in (400, 401, 403, 404, 413) or attempt == 4:
                raise
            time.sleep(2 ** attempt * 5 + random.random() * 3)
    raise RuntimeError("unreachable")


def file_lang(wav: Path, default: str) -> str | None:
    if wav.parent.name in LANGS:
        return wav.parent.name
    return None if default == "auto" else default


def duration(wav: Path) -> float:
    import soundfile as sf
    return sf.info(str(wav)).duration


# ---------------------------------------------------------------- main
def convert(wav: Path, cache: dict, lang: str | None, dicts: dict, overwrite: bool) -> dict:
    resp = cache["response"]
    text = (resp.get("text") or "").strip()
    lang = lang or WHISPER_LANG.get(str(resp.get("language", "")).lower())
    row = {"name": wav.stem, "lang": lang or "?", "raw_text": text, "lab": "", "problems": ""}
    if lang not in G2P:
        row.update(status="unknown_lang", problems=f"whisper language={resp.get('language')}")
        return row
    clean = unicodedata.normalize("NFKC", text)
    if not clean:
        row["status"] = "empty"
    elif JUNK.search(clean):
        row.update(status="junk", problems="whisper hallucination (credits/subtitles)")
    else:
        syl, bad = G2P[lang](clean, dicts[lang])
        row["lab"] = " ".join(syl)
        if REPEAT.search(clean):
            bad = bad + ["looped text"]
        if re.search(r"\d", clean):  # 520 五百二十 or 五二零? 2024 二千 or 两千? listen and fix
            bad = bad + ["number:" + "/".join(re.findall(r"\d+", clean))]
        if not syl:
            row["status"] = "empty"
        elif bad:
            row.update(status="review", problems=" ".join(dict.fromkeys(bad)))
        else:
            row["status"] = "ok"
    # MinLabel reads raw_text/lab from the json; the .lab is what HFA consumes
    js = wav.with_suffix(".json")
    if overwrite or not js.exists():
        js.write_text(json.dumps({"lab": row["lab"], "lab_without_tone": row["lab"], "raw_text": text},
                                 ensure_ascii=False, indent=4), encoding="utf-8")
    lab = wav.with_suffix(".lab")
    if row["status"] == "ok" and (overwrite or not lab.exists()):
        lab.write_text(row["lab"], encoding="utf-8")
    elif row["status"] != "ok" and lab.exists() and overwrite:
        lab.unlink()  # a stale lab would be aligned as if it were right
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav_dir", type=Path, help="folder of sliced wavs (searched recursively)")
    ap.add_argument("--lang", default="auto", choices=("auto",) + LANGS)
    ap.add_argument("--dict", action="append", default=[], metavar="LANG=PATH",
                    help="override a dictionary, e.g. --dict zh=ds-zh-pinyin-lite.txt")
    ap.add_argument("--ja_sokuon", default="cl", choices=("cl", "drop"),
                    help="っ as 'cl' (dictionary default) or dropped; keep it consistent within a dataset")
    ap.add_argument("--workers", type=int, default=12,
                    help="parallel Whisper requests (default 12); lower it if you hit the API rate limit")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offline", action="store_true", help="only use cached Whisper responses")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and call Whisper again")
    ap.add_argument("--overwrite", action="store_true", help="replace existing .lab/.json (hand edits are lost)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    global JA_SOKUON
    JA_SOKUON = a.ja_sokuon

    dict_paths = dict(DEFAULT_DICTS)
    for d in a.dict:
        k, v = d.split("=", 1)
        dict_paths[k] = Path(v).expanduser()
    wavs = sorted(p for p in a.wav_dir.expanduser().rglob("*.wav") if ".whisper" not in p.parts)
    if not wavs:
        sys.exit(f"no wav under {a.wav_dir}")
    cache_of = lambda w: w.parent / ".whisper" / f"{w.stem}.json"
    todo = [w for w in wavs if a.refresh or not cache_of(w).exists()]
    if a.limit:
        todo = todo[: a.limit]
    langs = {file_lang(w, a.lang) for w in wavs}
    print(f"wavs={len(wavs)} cached={len(wavs) - len([w for w in wavs if not cache_of(w).exists()])} "
          f"to_send={0 if a.offline else len(todo)} langs={sorted(l or 'auto' for l in langs)}")
    if a.dry_run:
        mins = sum(duration(w) for w in todo) / 60
        print(f"would send {len(todo)} files, {mins:.1f} min audio, about ${mins * PRICE_PER_MIN:.2f}")
        for k in sorted(l for l in langs if l) or LANGS:
            print(f"  dict {k}: {dict_paths[k]} {'OK' if dict_paths[k].exists() else 'MISSING'}")
        return
    dicts = {k: load_dict(p) for k, p in dict_paths.items() if p.exists()}

    if todo and not a.offline:
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set (see step 0 of the guide)")
        from openai import OpenAI
        client, lock, done = OpenAI(), threading.Lock(), [0]

        def job(w: Path):
            res = transcribe(client, w, file_lang(w, a.lang))
            c = cache_of(w)
            c.parent.mkdir(exist_ok=True)
            tmp = c.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            tmp.replace(c)
            with lock:
                done[0] += 1
                print(f"[{done[0]}/{len(todo)}] {w.name}: {res['response'].get('text', '').strip()[:40]}",
                      flush=True)

        with cf.ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(job, w): w for w in todo}
            for f in cf.as_completed(futs):
                if f.exception():
                    e = f.exception()
                    if getattr(e, "status_code", None) in (401, 403):
                        ex.shutdown(cancel_futures=True)
                        sys.exit(f"API refused the key: {e}")
                    print(f"  FAILED {futs[f].name}: {type(e).__name__} {str(e)[:150]}")

    rows = []
    for w in wavs:
        c = cache_of(w)
        if not c.exists():
            continue
        lang = file_lang(w, a.lang)
        if lang and lang not in dicts:
            sys.exit(f"no dictionary for {lang}: {dict_paths.get(lang)}")
        rows.append(convert(w, json.loads(c.read_text(encoding="utf-8")), lang, dicts, a.overwrite))
    report = a.wav_dir.expanduser() / "whisper_lab_report.csv"
    with open(report, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, ["name", "lang", "status", "raw_text", "lab", "problems"])
        wr.writeheader()
        wr.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\nlab written for status=ok; others need MinLabel or deletion. {counts}\nreport: {report}")


if __name__ == "__main__":
    main()
