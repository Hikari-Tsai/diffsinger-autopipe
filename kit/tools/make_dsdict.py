"""DiffSinger dictionary (.txt) -> OpenUtau dsdict.yaml.

A DiffSinger dictionary has one syllable per line: `<syllable>\t<phoneme> <phoneme> ...`.
OpenUtau's DiffSinger phonemizers read dsdict.yaml from the voicebank:
  entries: grapheme (syllable) -> phonemes
  symbols: every phoneme with a type; the phonemizer only needs to know vowel vs consonant
           (it puts the note onset on the first vowel), so consonants are written as "stop".

A phoneme is treated as a vowel when it is the last phoneme of some syllable (the syllable
nucleus in zh / ja dictionaries). Check the printed vowel list once; fix by hand with --vowels.

  python make_dsdict.py dictionaries/dictionary-ja.txt dsdict.yaml
  python make_dsdict.py my_dict.txt dsdict.yaml --vowels "a i u e o N"
"""
import argparse
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("dictionary")
ap.add_argument("out")
ap.add_argument("--vowels", help="space-separated list that overrides the automatic vowel detection")
a = ap.parse_args()

entries, phonemes, finals = [], [], set()
for line in Path(a.dictionary).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    syl, ph = line.split("\t", 1)
    ph = ph.split()
    entries.append({"grapheme": syl, "phonemes": ph})
    finals.add(ph[-1])
    for p in ph:
        if p not in phonemes:
            phonemes.append(p)

vowels = set(a.vowels.split()) if a.vowels else finals
special = {"SP", "AP"}
symbols = [{"symbol": "SP", "type": "vowel"}, {"symbol": "AP", "type": "vowel"}]
symbols += [{"symbol": p, "type": "vowel" if p in vowels else "stop"} for p in phonemes if p not in special]
entries = [{"grapheme": "SP", "phonemes": ["SP"]}, {"grapheme": "AP", "phonemes": ["AP"]}] + \
          [e for e in entries if e["grapheme"] not in special]

Path(a.out).write_text(yaml.safe_dump({"symbols": symbols, "entries": entries}, allow_unicode=True,
                                      sort_keys=False), encoding="utf-8")
print(f"{len(entries)} entries, {len(phonemes)} phonemes -> {a.out}")
print("vowels:", " ".join(p for p in phonemes if p in vowels and p not in special))
