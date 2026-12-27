#!/usr/bin/env python3
"""
sermon-edit — one-command cleanup for recorded messages.

Stages (all cached under ./cache/<name>/ so re-runs are instant):
  1. decode     original audio -> 16k mono wav
  2. transcribe faster-whisper -> words.jsonl (word timestamps)
  3. analyze    -> plan.json + cuts.txt     (cuts.txt is yours to review/edit)
  4. render     cuts.txt -> denoise -> cut -> "<name> (edited).mp3"

Usage:
  ./sermon_edit.py run "file.mp3"        analyze + render in one go
  ./sermon_edit.py analyze "file.mp3"    stop at cuts.txt so you can review
  ./sermon_edit.py render "file.mp3"     apply (edited) cuts.txt
  ./sermon_edit.py batch /path/folder    process a whole folder overnight
  ./sermon_edit.py status /path/folder   show per-file progress
  ./sermon_edit.py setup                 install dependencies

cuts.txt rules:
  - START <sec>   first second of audio to keep
  - CUT <a> <b> <reason>   delete a line to KEEP that part of the audio
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

BASE = Path(__file__).resolve().parent
CACHE = BASE / "cache"

CFG = dict(
    model="base",
    chunk_s=3000,            # transcription chunk length
    gap_gate_db=-28.0,       # every 32ms frame below this = silence
    min_gap=1.5,             # silences longer than this get trimmed
    gap_residual=0.35,       # keep this much of each trimmed gap
    min_keep=0.12,           # drop keep-chunks shorter than this
    pre_roll=0.25,           # audio kept before START
    fade=0.012,              # click-guard fade at each cut edge (seconds)
    # fillers
    filler_max=0.7,
    filler_p=0.3,
    word_margin=0.03,
    # start detection
    dense_bin=5.0,
    dense_cov=0.40,
    min_dense_run=180.0,
    dense_gap=30.0,
    coh_thresh=0.12,         # chunk-to-chunk TF-IDF coherence of a message run
    match_thresh=0.12,       # chunk->topic similarity to mark message start
    # off-topic detection (semantic embeddings vs. main topic; reviewed in cuts.txt)
    embed_model=BASE / "models" / "bge-small",
    offtopic_chunk_s=45.0,
    offtopic_thresh=-0.12,   # centered cosine; below = tangent candidate
    offtopic_min_block=5.0,
    offtopic_max_block=900.0,
    offtopic_min_words=6,
    # crowd / laughter bursts (isolated loud events with no speech over them)
    crowd_peak_db=-10.0,
    crowd_min=1.5,
    crowd_max=8.0,
    crowd_quiet_db=-20.0,    # shoulders of a real crowd burst must be quiet
    crowd_isolate=2.0,
    # output
    bitrate="192k",
    mp3_ceiling=0.79,        # pre-encode ceiling; MP3 overshoots ~1.8 dB
    denoise="highpass=f=75,afftdn=nr=15:nf=-40",
    sr16=16000,
    sr48=48000,
    filler_set={"um", "uh", "uhh", "umm", "uhm", "er", "erm", "ah", "aah",
                "hmm", "hm", "mm", "mmm", "mhm", "mm-hmm", "huh", "eh", "err"},
)

STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can cannot could couldn't did didn't
do does doesn't doing don't down during each few for from further get got had
hadn't has hasn't have haven't having he her here hers herself him himself his
how i if in into is isn't it its itself just let me more most mustn't my myself
no nor not now of off on once only or other ought our ours ourselves out over
own same shall shan't she should shouldn't so some such than that the their theirs
them themselves then there these they this those through to too under until up
very was wasn't we were weren't what when where which while who whom why with
won't would wouldn't you your yours yourself yourselves also into like one two
come came goes go gonna going really think thought know knew right yeah okay okay
well even still because through after before where when what with have been were
they them their would could should there then than this that these those from
over only very much more most some such each both all any its our your his her
him she you said say says make made make way well way thing things say said
""".split())


# ---------------------------------------------------------------- environment

def ensure_env():
    """Make sure we run under a python that has numpy + faster-whisper."""
    def has_deps():
        try:
            import numpy            # noqa
            import faster_whisper   # noqa
            return True
        except ImportError:
            return False

    if has_deps():
        return
    if os.environ.get("SE_BOOT") == "1":
        sys.exit("dependencies missing and bootstrap already attempted — "
                 "run: python3 -m venv .venv && .venv/bin/pip install faster-whisper numpy")
    os.environ["SE_BOOT"] = "1"

    vpy = BASE / ".venv" / "bin" / "python"
    # fast path: copy the existing working venv
    src = Path("/tmp/opencode/aw")
    if not vpy.exists() and (src / "bin" / "python").exists():
        print("copying existing venv ->", vpy.parent)
        shutil.copytree(src, vpy.parent, symlinks=True)
    if not vpy.exists():
        print("creating venv (first-time pip install can take a while)...")
        subprocess.run([sys.executable, "-m", "venv", str(vpy.parent)], check=True)
        subprocess.run([str(vpy), "-m", "pip", "install", "-q",
                        "faster-whisper", "numpy"], check=True)
    os.execv(str(vpy), [str(vpy), str(Path(__file__).resolve())] + sys.argv[1:])


# ---------------------------------------------------------------- helpers

def sh(args, **kw):
    return subprocess.run(args, check=True, **kw)


def ffprobe_dur(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def cache_dir(audio: Path) -> Path:
    stem = audio.stem
    d = CACHE / stem
    meta = d / "meta.json"
    if meta.exists():
        try:
            if json.loads(meta.read_text()).get("audio") != str(audio.resolve()):
                d = CACHE / f"{stem}_{abs(hash(str(audio.resolve()))) % 10**6}"
        except Exception:
            pass
    d.mkdir(parents=True, exist_ok=True)
    if not meta.exists():
        meta.write_text(json.dumps({"audio": str(audio.resolve())}, indent=1))
    return d


def load_words(d: Path):
    """-> list of dicts {s,e,tok,p,rel} sorted by start."""
    words = []
    for line in open(d / "words.jsonl"):
        r = json.loads(line)
        rel = seg_reliable(r)
        for w in r.get("words", []):
            tok = w["w"].strip().lower().strip(",.?!;:")
            if tok:
                words.append({"s": w["s"], "e": w["e"], "tok": tok,
                              "p": w.get("p"), "rel": rel})
    words.sort(key=lambda x: x["s"])
    return words


def load_segments(d: Path):
    segs = []
    for line in open(d / "words.jsonl"):
        r = json.loads(line)
        r["rel"] = seg_reliable(r)
        segs.append(r)
    segs.sort(key=lambda x: x["start"])
    return segs


def seg_reliable(rec):
    ns = rec.get("no_speech_prob")
    al = rec.get("avg_logprob")
    if ns is None and al is None:
        return True
    if ns is not None and ns > 0.6:
        return False
    if al is not None and al < -1.2:
        return False
    return True


def db_frames(wav16: Path, np):
    """32ms non-overlapping RMS frames -> (db, t)."""
    w = wave.open(str(wav16), "rb")
    n = w.getnframes()
    raw = w.readframes(n)
    w.close()
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    fl = 512
    nfr = len(x) // fl
    x = x[: nfr * fl].reshape(nfr, fl)
    rms = np.sqrt(np.mean(x * x, axis=1)) / 32768.0
    db = 20 * np.log10(rms + 1e-9)
    t = np.arange(nfr) * fl / CFG["sr16"]
    return db, t


def runs_from_mask(mask, t, min_dur):
    """yield (a,b) for contiguous True runs lasting >= min_dur"""
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            dur = (j - i) * (t[1] - t[0]) if n > 1 else 0
            if dur >= min_dur:
                out.append((float(t[i]), float(t[j - 1]) + (t[1] - t[0])))
            i = j
        else:
            i += 1
    return out


# ---------------------------------------------------------------- stage: decode

def stage_decode(audio: Path, d: Path):
    out = d / "16k.wav"
    if out.exists():
        return out
    print("  decode ...", flush=True)
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(audio),
        "-ac", "1", "-ar", str(CFG["sr16"]), "-c:a", "pcm_s16le", str(out)])
    return out


# ---------------------------------------------------------------- stage: transcribe

def stage_transcribe(wav16: Path, d: Path, model_name: str, force=False):
    out = d / "words.jsonl"
    meta = d / "transcribe.json"
    if out.exists() and not force:
        try:
            if json.loads(meta.read_text())["model"] == model_name:
                print("  transcribe: cached")
                return out
        except Exception:
            pass

    import numpy as np
    from faster_whisper import WhisperModel

    print(f"  transcribe (model={model_name}) ...", flush=True)
    # if the model is already cached, never touch the network (HF checks hang)
    hf_root = Path(os.environ.get("HF_HOME",
                                  str(Path.home() / ".cache" / "huggingface")))
    cached = (hf_root / "hub" / f"models--Systran--faster-whisper-{model_name}").exists()
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         cpu_threads=os.cpu_count() or 8,
                         local_files_only=cached)
    w = wave.open(str(wav16), "rb")
    sr = w.getframerate()
    total = w.getnframes()
    chunk_n = CFG["chunk_s"] * sr
    t0 = time.time()
    with open(out, "w") as f:
        off = 0.0
        while True:
            raw = w.readframes(chunk_n)
            if not raw:
                break
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            segs, _ = model.transcribe(
                data, beam_size=1, word_timestamps=True, vad_filter=False,
                condition_on_previous_text=False)
            for seg in segs:
                rec = {
                    "start": seg.start + off, "end": seg.end + off,
                    "text": seg.text,
                    "no_speech_prob": getattr(seg, "no_speech_prob", None),
                    "avg_logprob": getattr(seg, "avg_logprob", None),
                    "words": [{"w": wd.word, "s": wd.start + off,
                               "e": wd.end + off, "p": wd.probability}
                              for wd in (seg.words or [])],
                }
                f.write(json.dumps(rec) + "\n")
            off += len(data) / sr
            print(f"    ...{off:.0f}s elapsed={time.time()-t0:.0f}s", flush=True)
        f.flush()
    w.close()
    meta.write_text(json.dumps({"model": model_name}))
    print(f"  transcribe done in {time.time()-t0:.0f}s")
    return out


# ---------------------------------------------------------------- text utils

def tokenize(text):
    toks = re.findall(r"[a-z']{3,}", text.lower())
    return [t for t in toks if t not in STOPWORDS and not t.endswith("'s")]


class Tfidf:
    def __init__(self, texts):
        self.n = len(texts)
        docs = [tokenize(t) for t in texts]
        df = {}
        for doc in docs:
            for w in set(doc):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log((self.n + 1) / (c + 1)) + 1
                    for w, c in df.items()}
        self.vecs = []
        for doc in docs:
            tf = {}
            for w in doc:
                tf[w] = tf.get(w, 0) + 1
            v = {w: c * self.idf[w] for w, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vecs.append({w: x / norm for w, x in v.items()})

    @staticmethod
    def cos(a, b):
        if not a or not b:
            return 0.0
        if len(b) < len(a):
            a, b = b, a
        return sum(x * b.get(w, 0.0) for w, x in a.items())


def build_chunks(segs, target_s, start=0.0, end=None, min_words=1):
    """group whisper segments into ~target_s second chunks (absolute times)."""
    chunks = []
    cur = []
    cur_start = None
    for r in segs:
        if r["end"] <= start:
            continue
        if end is not None and r["start"] >= end:
            break
        if not cur:
            cur_start = r["start"]
        cur.append(r)
        if r["end"] - cur_start >= target_s:
            chunks.append(_mk_chunk(cur, cur_start))
            cur, cur_start = [], None
    if cur:
        chunks.append(_mk_chunk(cur, cur_start))
    return [c for c in chunks if c["nwords"] >= min_words]


def _mk_chunk(seg_list, start):
    text = " ".join(r["text"].strip() for r in seg_list).replace("\n", " ")
    return {"start": start, "end": seg_list[-1]["end"], "text": text,
            "nwords": sum(len(r.get("words", [])) for r in seg_list),
            "rel": all(r.get("rel", True) for r in seg_list)}


# ---------------------------------------------------------------- stage: analyze

def dense_runs(words, dur):
    """runs of reliable dense speech (bins of dense_bin with cov>=dense_cov,
    merged across gaps <= dense_gap, lasting >= min_dense_run)."""
    bsz, cov_min = CFG["dense_bin"], CFG["dense_cov"]
    nb = int(dur / bsz) + 1
    cov = [0.0] * nb
    for w in words:
        if not w["rel"]:
            continue
        i0 = int(w["s"] / bsz)
        i1 = int(w["e"] / bsz)
        for i in range(max(0, i0), min(nb, i1 + 1)):
            a = max(w["s"], i * bsz)
            b = min(w["e"], (i + 1) * bsz)
            if b > a:
                cov[i] += (b - a) / bsz
    mask = [c >= cov_min for c in cov]
    # merge runs across small gaps
    runs = []
    i = 0
    while i < nb:
        if mask[i]:
            j = i
            last_on = i
            while j < nb:
                if mask[j]:
                    last_on = j
                    j += 1
                elif (j - last_on) * bsz <= CFG["dense_gap"]:
                    j += 1
                else:
                    break
            a, b = i * bsz, (last_on + 1) * bsz
            if b - a >= CFG["min_dense_run"]:
                runs.append((a, b))
            i = j
        else:
            i += 1
    return runs


def detect_start(segs, words, dur):
    """-> (chosen_start, candidates[{t,dur,coh,text}])"""
    chunks = build_chunks(segs, 60.0, min_words=5)
    runs = dense_runs(words, dur)
    if not runs:
        # fallback: first reliable word
        for w in words:
            if w["rel"]:
                return max(0.0, w["s"] - CFG["pre_roll"]), []
        return 0.0, []

    cand = []
    for (a, b) in runs:
        rc = [c for c in chunks if c["start"] < b and c["end"] > a]
        if len(rc) < 3:
            continue
        vecs = Tfidf([c["text"] for c in rc]).vecs
        cohs = [Tfidf.cos(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
        coh = sum(cohs) / len(cohs) if cohs else 0.0
        first = next((w for w in words if w["rel"] and a <= w["s"] < b), None)
        cand.append({"t": round(a, 1), "dur": round(b - a, 1),
                     "coh": round(coh, 3),
                     "text": (first["tok"] if first else "")})
    if not cand:
        a = runs[0][0]
        w0 = next((w for w in words if w["rel"] and w["s"] >= a), None)
        t = (w0["s"] if w0 else a) - CFG["pre_roll"]
        return max(0.0, t), []

    # the message = longest coherent run
    coherent = [c for c in cand if c["coh"] >= CFG["coh_thresh"]] or cand
    chosen = max(coherent, key=lambda c: (c["dur"], -c["t"]))

    # refine: first chunk inside the run that matches the run's late topic
    a, b = chosen["t"], chosen["t"] + chosen["dur"]
    rc = [c for c in chunks if c["start"] < b and c["end"] > a]
    if len(rc) >= 4:
        tail = rc[int(len(rc) * 0.4):]
        tf = Tfidf([c["text"] for c in rc])
        tail_idx = [rc.index(c) for c in tail]
        medoid = min(tail_idx,
                     key=lambda i: -sum(Tfidf.cos(tf.vecs[i], tf.vecs[j])
                                        for j in tail_idx) / len(tail_idx))
        core = tf.vecs[medoid]
        mt = CFG["match_thresh"]
        for i, c in enumerate(rc):
            if Tfidf.cos(tf.vecs[i], core) >= mt and \
               all(Tfidf.cos(tf.vecs[k], core) >= mt * 0.8
                   for k in range(i + 1, min(i + 4, len(rc)))):
                # first reliable word at/after this chunk
                w0 = next((w for w in words
                           if w["rel"] and w["s"] >= c["start"] - 2.0), None)
                if w0:
                    return max(0.0, w0["s"] - CFG["pre_roll"]), cand
                break

    w0 = next((w for w in words if w["rel"] and w["s"] >= a), None)
    t = (w0["s"] if w0 else a) - CFG["pre_roll"]
    return max(0.0, t), cand


def find_gaps(db, t, start, np):
    mask = (db < CFG["gap_gate_db"]) & (t >= start)
    return runs_from_mask(mask, t, CFG["min_gap"])


def find_fillers(words, start):
    out = []
    F = CFG["filler_set"]
    for i, w in enumerate(words):
        if w["tok"] not in F:
            continue
        if w["p"] is not None and w["p"] < CFG["filler_p"]:
            continue
        dur = w["e"] - w["s"]
        if dur <= 0 or dur > CFG["filler_max"]:
            continue
        prev = words[i - 1] if i > 0 else None
        nxt = words[i + 1] if i + 1 < len(words) else None
        ctx = False
        lo, hi = w["s"] - 0.02, w["e"] + 0.06
        if prev and 0 <= w["s"] - prev["e"] <= 1.2:
            ctx = True
            lo = max(lo, prev["e"] + CFG["word_margin"])
        if nxt and 0 <= nxt["s"] - w["e"] <= 1.2:
            ctx = True
            hi = min(hi, nxt["s"] - CFG["word_margin"])
        if not ctx or hi - lo < 0.03 or lo < start:
            continue
        out.append((round(lo, 2), round(hi, 2), w["tok"]))
    return out


def find_crowd(db, t, words, start):
    """isolated loud bursts (laughter/applause/amen) with quiet shoulders —
    loud peaks sandwiched between words are just the preacher shouting."""
    mask = (db > CFG["crowd_peak_db"]) & (t >= start)
    runs = runs_from_mask(mask, t, CFG["crowd_min"])
    out = []
    cores = [(w["s"] + 0.05, w["e"] - 0.05) for w in words]
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.032

    def shoulder(a, b):
        i0 = max(0, int((a - CFG["crowd_isolate"]) / dt))
        i1 = max(0, int((a - 0.1) / dt))
        j0 = min(len(db), int((b + 0.1) / dt))
        j1 = min(len(db), int((b + CFG["crowd_isolate"]) / dt))
        before = db[i0:i1].mean() if i1 > i0 else -99
        after = db[j0:j1].mean() if j1 > j0 else -99
        return before < CFG["crowd_quiet_db"] and after < CFG["crowd_quiet_db"]

    for a, b in runs:
        if b - a > CFG["crowd_max"]:
            continue
        if any(cs < b and ce > a for cs, ce in cores):
            continue
        if not shoulder(a, b):
            continue
        out.append((round(a, 2), round(b, 2)))
    return out


class Embedder:
    """bge-small ONNX embeddings with mean-centering (all-but-the-top)."""
    _inst = None

    def __init__(self):
        mdir = Path(CFG["embed_model"])
        model = mdir / "model_quantized.onnx"
        tokf = mdir / "tokenizer.json"
        if not (model.exists() and tokf.exists()):
            raise RuntimeError(
                f"embedding model missing in {mdir} — run: sermon_edit.py setup")
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(tokf))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(str(model),
                                         providers=["CPUExecutionProvider"])

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def embed(self, texts, batch=32):
        import numpy as np
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            m = np.array([e.attention_mask for e in enc], dtype=np.int64)
            t = np.array([e.type_ids for e in enc], dtype=np.int64)
            h = self.sess.run(None, {"input_ids": ids, "attention_mask": m,
                                     "token_type_ids": t})[0]
            out.append(h[:, 0, :])          # CLS token
        V = np.vstack(out).astype(np.float64)
        V -= V.mean(axis=0, keepdims=True)  # center: kills generic-church bias
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        return V


def find_offtopic(segs, start, dur, words, dense_mask=None):
    """flag blocks whose embedding is far from the message's main topic."""
    import numpy as np
    chunks = build_chunks(segs, CFG["offtopic_chunk_s"], start=start,
                          min_words=CFG["offtopic_min_words"])
    after = [c for c in chunks if c["start"] >= start]
    if len(after) < 6:
        return [], []
    try:
        emb = Embedder.get()
    except Exception as e:
        print(f"  WARN: off-topic detection unavailable ({e})")
        return [], [f"off-topic skipped: {e}"]
    V = emb.embed([c["text"] for c in after])
    # topic core = medoid (max mean similarity within the message)
    S = V @ V.T
    core = V[int(np.argmax(S.mean(axis=1)))]
    sims = V @ core

    flags = [(i, float(sims[i])) for i in range(len(after))
             if sims[i] < CFG["offtopic_thresh"]]
    blocks = []
    for i, sim in flags:
        c = after[i]
        if blocks and c["start"] - blocks[-1]["end"] <= 70:
            blocks[-1]["end"] = c["end"]
            blocks[-1]["sim"] = min(blocks[-1]["sim"], sim)
            blocks[-1]["text"] += " " + c["text"]
        else:
            blocks.append({"start": c["start"], "end": c["end"],
                           "sim": sim, "text": c["text"]})

    cuts, warns = [], []
    for blk in blocks:
        if blk["end"] - blk["start"] < CFG["offtopic_min_block"]:
            continue
        if blk["end"] - blk["start"] > CFG["offtopic_max_block"]:
            warns.append(f"off-topic block {blk['start']:.0f}-{blk['end']:.0f} "
                         f"too long ({(blk['end']-blk['start'])/60:.1f} min) — "
                         f"not auto-cut, review manually")
            continue
        if dense_mask is not None:
            t_bin = CFG["dense_bin"]
            i0 = int(blk["start"] / t_bin)
            i1 = int(blk["end"] / t_bin)
            cov = sum(dense_mask[i0:min(i1, len(dense_mask))]) * t_bin
            if cov >= CFG["min_dense_run"]:
                warns.append(f"block {blk['start']:.0f}-{blk['end']:.0f} "
                             f"contains ~{cov:.0f}s of dense speech — "
                             f"looks like another message; not auto-cut")
                continue
        cuts.append((round(blk["start"], 2), round(blk["end"], 2),
                     round(blk["sim"], 2), blk["text"][:90]))
    return cuts, warns


def dense_mask_words(words, dur):
    bsz = CFG["dense_bin"]
    nb = int(dur / bsz) + 1
    mask = [False] * nb
    cov = [0.0] * nb
    for w in words:
        if not w["rel"]:
            continue
        i0, i1 = int(w["s"] / bsz), int(w["e"] / bsz)
        for i in range(max(0, i0), min(nb, i1 + 1)):
            a = max(w["s"], i * bsz)
            b = min(w["e"], (i + 1) * bsz)
            if b > a:
                cov[i] += (b - a) / bsz
    return [c >= CFG["dense_cov"] for c in cov]


def cmd_analyze(args):
    audio = Path(args.audio).resolve()
    d = cache_dir(audio)
    dur = ffprobe_dur(audio)
    wav16 = stage_decode(audio, d)
    stage_transcribe(wav16, d, args.model, force=args.force_transcribe)

    import numpy as np
    print("  analyze ...", flush=True)
    words = load_words(d)
    segs = load_segments(d)
    if not words:
        sys.exit("no speech detected in this file")

    rms_p = d / "rms.npy"
    if rms_p.exists():
        db = np.load(rms_p)
        t = np.arange(len(db)) * 512 / CFG["sr16"]
    else:
        db, t = db_frames(wav16, np)
        np.save(rms_p, db)

    start, cands = detect_start(segs, words, dur)
    if args.start is not None:
        start = max(0.0, float(args.start) - CFG["pre_roll"])
        print(f"  start: {start:.1f} (manual, {args.start} - preroll)")
    else:
        print(f"  start: {start:.1f} (auto)")
        for c in cands[:6]:
            print(f"    cand {c['t']:8.1f} dur={c['dur']:7.1f} "
                  f"coh={c['coh']:.2f}  {c['text'][:40]}")

    gaps = find_gaps(db, t, start, np)
    fillers = find_fillers(words, start)
    crowd = find_crowd(db, t, words, start)
    offtopic, warns = find_offtopic(segs, start, dur, words,
                                    dense_mask_words(words, dur))
    for w_ in warns:
        print("  WARN:", w_)

    plan = {
        "audio": str(audio), "duration": dur, "model": args.model,
        "start": round(start, 2),
        "candidates": cands,
        "gaps": [[round(a, 2), round(b, 2)] for a, b in gaps],
        "fillers": fillers,
        "crowd": crowd,
        "offtopic": offtopic,
        "warnings": warns,
        "stats": {
            "gap_min": round(sum(b - a for a, b in gaps) / 60, 2),
            "n_gap": len(gaps), "n_filler": len(fillers),
            "n_crowd": len(crowd), "n_offtopic": len(offtopic),
            "offtopic_min": round(sum(b - a for a, b, *_ in offtopic) / 60, 2),
        },
    }
    (d / "plan.json").write_text(json.dumps(plan, indent=1))
    print("  stats:", json.dumps(plan["stats"]))

    cuts_p = d / "cuts.txt"
    if cuts_p.exists() and not args.force_cuts:
        print(f"  cuts.txt exists — NOT overwritten ({cuts_p})")
        print("  re-run with --force-cuts to regenerate (discards your edits)")
    else:
        write_cuts(plan, cuts_p)
        print(f"  wrote {cuts_p}")
    print("  next: review cuts.txt, then:  sermon_edit.py render",
          f'"{audio.name}"')


def write_cuts(plan, path: Path):
    L = ["# sermon-edit cuts file",
         "# HOW TO: delete any CUT line to KEEP that part of the audio.",
         "# Do not add lines. START = first second of audio to keep.",
         f"# generated: {time.strftime('%Y-%m-%d %H:%M')}",
         ""]
    L.append(f"START {plan['start']:.2f}")
    L.append("# --- auto start candidates (reference only) ---")
    for c in plan.get("candidates", [])[:8]:
        L.append(f"# cand {c['t']:.1f} dur={c['dur']:.0f} coh={c['coh']:.2f} "
                 f"\"{c['text'][:60]}\"")
    L.append("")
    L.append("# --- empty spaces ---")
    for a, b in plan["gaps"]:
        L.append(f"CUT {a:.2f} {b:.2f} silence")
    L.append("")
    L.append("# --- filler words ---")
    for a, b, tok in plan["fillers"]:
        L.append(f"CUT {a:.2f} {b:.2f} filler \"{tok}\"")
    L.append("")
    L.append("# --- off-topic / tangents (semantic similarity vs main topic) — VERIFY each ---")
    for a, b, sim, txt in plan["offtopic"]:
        L.append(f'CUT {a:.2f} {b:.2f} offtopic sim={sim} "{txt}"')
    L.append("")
    L.append("# --- crowd bursts / laughter (no speech detected) ---")
    for a, b in plan["crowd"]:
        L.append(f"CUT {a:.2f} {b:.2f} crowd")
    L.append("")
    path.write_text("\n".join(L))


def parse_cuts(path: Path):
    start = None
    cuts = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 3)
        if parts[0].upper() == "START" and len(parts) >= 2:
            start = float(parts[1])
        elif parts[0].upper() == "CUT" and len(parts) >= 3:
            cuts.append((float(parts[1]), float(parts[2]),
                         parts[3] if len(parts) > 3 else ""))
    if start is None:
        sys.exit(f"no START line in {path}")
    cuts.sort()
    return start, cuts


# ---------------------------------------------------------------- stage: render

def stage_denoise(audio: Path, d: Path):
    out = d / "denoised48k.wav"
    if out.exists():
        return out
    print("  denoise ...", flush=True)
    sh(["ffmpeg", "-y", "-v", "error", "-i", str(audio),
        "-af", CFG["denoise"], "-ac", "1", "-ar", str(CFG["sr48"]),
        "-c:a", "pcm_s16le", str(out)])
    return out


def build_keeps(start, cuts, dur, np):
    removals = []
    for a, b, _r in cuts:
        if b <= start:
            continue
        a = max(a, start)
        if a < b:
            removals.append([a, b])
    removals.sort()
    merged = []
    for a, b in removals:
        if merged and a <= merged[-1][1] + 0.01:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    keeps = []
    cursor = start
    for a, b in merged:
        if a > cursor:
            keeps.append([cursor, min(a, dur)])
        cursor = max(cursor, b)
    if cursor < dur:
        keeps.append([cursor, dur])
    keeps = [[max(0.0, a), min(dur, b)] for a, b in keeps
             if b - a >= CFG["min_keep"]]
    return keeps


def cut_wav(keeps, src_wav: Path, out_wav: Path, np):
    import numpy as np
    src = wave.open(str(src_wav), "rb")
    sr = src.getframerate()
    nch = src.getnchannels()
    fade = max(1, int(CFG["fade"] * sr))
    out = wave.open(str(out_wav), "wb")
    out.setnchannels(nch)
    out.setsampwidth(2)
    out.setframerate(sr)
    total = 0
    for a, b in keeps:
        s0 = int(round(a * sr))
        s1 = min(int(round(b * sr)), src.getnframes())
        if s1 <= s0:
            continue
        src.setpos(s0)
        raw = src.readframes(s1 - s0)
        x = np.frombuffer(raw, dtype=np.int16).reshape(-1, nch).astype(np.float32)
        fl = min(fade, len(x) // 2)
        if fl > 0:
            ramp = np.linspace(0.0, 1.0, fl, dtype=np.float32)
            x[:fl] *= ramp[:, None]
            x[-fl:] *= ramp[::-1][:, None]
        out.writeframes(np.clip(x, -32768, 32767).astype(np.int16).tobytes())
        total += len(x)
    out.close()
    src.close()
    return total / sr


def cmd_render(args):
    audio = Path(args.audio).resolve()
    d = cache_dir(audio)
    cuts_p = d / "cuts.txt"
    if not cuts_p.exists():
        sys.exit(f"missing {cuts_p} — run analyze first")
    start, cuts = parse_cuts(cuts_p)
    dur = ffprobe_dur(audio)

    keeps = build_keeps(start, cuts, dur, None)
    kept = sum(b - a for a, b in keeps)
    print(f"  keep: {len(keeps)} chunks, {kept/60:.1f} min "
          f"(removed {(dur-kept)/60:.1f} min)")

    den = stage_denoise(audio, d)
    cutp = d / "cut48k.wav"
    print("  cut ...", flush=True)
    sec = cut_wav(keeps, den, cutp, None)
    print(f"  cut done: {sec/60:.1f} min")

    out = audio.with_name(audio.stem + " (edited).mp3")
    if args.format == "wav":
        out = audio.with_name(audio.stem + " (edited).wav")
    print(f"  encode -> {out.name} ({args.bitrate}) ...", flush=True)
    af = (f"alimiter=limit={CFG['mp3_ceiling']}:level=false:latency=true"
          if out.suffix == ".mp3" else
          f"alimiter=limit=0.95:level=false:latency=true")
    if out.suffix == ".mp3":
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(cutp), "-af", af,
            "-c:a", "libmp3lame", "-b:a", args.bitrate, str(out)])
    else:
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(cutp), "-af", af,
            "-c:a", "pcm_s16le", str(out)])
    print(f"  done -> {out}")
    return out


def cmd_run(args):
    cmd_analyze(args)
    print()
    cmd_render(args)


def cmd_batch(args):
    folder = Path(args.folder).resolve()
    exts = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".wma"}
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in exts and " (edited)" not in p.stem)
    if not files:
        sys.exit(f"no audio files in {folder}")
    print(f"{len(files)} file(s) in {folder}")
    ok = fail = skip = 0
    for i, f in enumerate(files, 1):
        out = f.with_name(f.stem + " (edited).mp3")
        if out.exists() and not args.force:
            print(f"[{i}/{len(files)}] SKIP (done): {f.name}")
            skip += 1
            continue
        print(f"\n[{i}/{len(files)}] {f.name}")
        t0 = time.time()
        try:
            ns = dict(vars(args))
            ns["audio"] = str(f)
            cmd_run(_A(ns))
            ok += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            fail += 1
        print(f"  file time {time.time()-t0:.0f}s")
    print(f"\nbatch done: {ok} ok, {fail} failed, {skip} skipped")


class _A:
    def __init__(self, d):
        self.__dict__.update(d)


def cmd_status(args):
    folder = Path(args.folder).resolve()
    exts = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".wma"}
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in exts and " (edited)" not in p.stem)
    for f in files:
        d = cache_dir(f)
        out = f.with_name(f.stem + " (edited).mp3")
        marks = [
            ("decode" if (d / "16k.wav").exists() else "-"),
            ("transcribed" if (d / "words.jsonl").exists() else "-"),
            ("planned" if (d / "plan.json").exists() else "-"),
            ("cuts" if (d / "cuts.txt").exists() else "-"),
            ("RENDERED" if out.exists() else "-"),
        ]
        print(f"{f.name[:50]:52s} " + " ".join(f"{m:11s}" for m in marks))


def download_embed_model():
    """fetch bge-small ONNX (34 MB) directly — resumable, no HF API needed."""
    mdir = Path(CFG["embed_model"])
    mdir.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/"
    files = {
        "model_quantized.onnx": base + "onnx/model_quantized.onnx",
        "tokenizer.json": base + "tokenizer.json",
        "config.json": base + "config.json",
        "tokenizer_config.json": base + "tokenizer_config.json",
        "special_tokens_map.json": base + "special_tokens_map.json",
    }
    for name, url in files.items():
        dst = mdir / name
        if dst.exists() and dst.stat().st_size > 50:
            continue
        print(f"  downloading {name} ...", flush=True)
        for attempt in range(6):
            r = subprocess.run(["curl", "-sL", "-C", "-", "--retry", "5",
                                "--retry-delay", "2", "--connect-timeout", "10",
                                "--max-time", "180", "-o", str(dst), url])
            if r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000:
                break
            time.sleep(2)
        else:
            sys.exit(f"failed to download {url}")
    print("  embedding model ready:", mdir)


def cmd_setup(args):
    ensure_env()
    print("environment ok")
    import numpy            # noqa
    import faster_whisper   # noqa
    print("numpy + faster-whisper OK")
    download_embed_model()
    print("setup complete")


# ---------------------------------------------------------------- main

def main():
    import argparse
    p = argparse.ArgumentParser(prog="sermon_edit",
                                description="trim/denoise/clean recorded messages")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_audio(sp):
        sp.add_argument("audio")

    sp = sub.add_parser("analyze", help="transcribe + build cuts.txt")
    add_audio(sp)
    sp.add_argument("--start", type=float, default=None,
                    help="force message start (seconds)")
    sp.add_argument("--model", default=CFG["model"])
    sp.add_argument("--force-transcribe", action="store_true")
    sp.add_argument("--force-cuts", action="store_true",
                    help="regenerate cuts.txt (discards edits)")
    sp.set_defaults(fn=cmd_analyze)

    sp = sub.add_parser("render", help="apply cuts.txt -> edited mp3")
    add_audio(sp)
    sp.add_argument("--bitrate", default=CFG["bitrate"])
    sp.add_argument("--format", choices=["mp3", "wav"], default="mp3")
    sp.set_defaults(fn=cmd_render)

    sp = sub.add_parser("run", help="analyze + render")
    add_audio(sp)
    sp.add_argument("--start", type=float, default=None)
    sp.add_argument("--model", default=CFG["model"])
    sp.add_argument("--force-transcribe", action="store_true")
    sp.add_argument("--force-cuts", action="store_true")
    sp.add_argument("--bitrate", default=CFG["bitrate"])
    sp.add_argument("--format", choices=["mp3", "wav"], default="mp3")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("batch", help="process every audio file in a folder")
    sp.add_argument("folder")
    sp.add_argument("--start", type=float, default=None)
    sp.add_argument("--model", default=CFG["model"])
    sp.add_argument("--force", action="store_true", help="re-render existing")
    sp.add_argument("--force-cuts", action="store_true")
    sp.add_argument("--force-transcribe", action="store_true")
    sp.add_argument("--bitrate", default=CFG["bitrate"])
    sp.add_argument("--format", choices=["mp3", "wav"], default="mp3")
    sp.set_defaults(fn=cmd_batch)

    sp = sub.add_parser("status", help="show progress for a folder")
    sp.add_argument("folder")
    sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("setup", help="install dependencies")
    sp.set_defaults(fn=cmd_setup)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    ensure_env()
    main()
