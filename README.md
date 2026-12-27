# Sermon Edit — plain English guide

You have a folder of long, messy recordings (worship, announcements, then the
actual message). This tool makes a clean MP3 of just the message:

- cuts everything before the message starts
- removes long silences, um/uh sounds, laughter pauses
- flags jokes/tangents you might want to remove (you approve each one)
- removes background noise
- saves it as `something (edited).mp3`

---

## Where things are

| What | Where |
|------|-------|
| The tool | `~/sermon-edit/sermon_edit.py` |
| Your UNEDITED audios | **any folder you want** — e.g. `~/Music/` or `~/Music/inbox/` |
| Your EDITED outputs | **same folder as the source**, named `name (edited).mp3` |
| Working files (big) | `~/sermon-edit/cache/` — safe to delete anytime |
| Your cut decisions | `~/sermon-edit/cache/<song>/cuts.txt` |

> Put unedited audios anywhere you like. The tool never moves or changes your
> originals — it only reads them and writes a new `(edited)` copy next to them.

---

## SETUP (do this once)

```bash
cd ~/sermon-edit
./sermon_edit.py setup
```

Checklist:
- [ ] `setup` finishes without errors (creates `.venv`, installs packages, downloads a 34 MB model)
- [ ] You have `ffmpeg` installed (you already do)

That's it. Never run setup again.

---

## SCENARIO 1 — Clean up ONE file

```bash
cd ~/sermon-edit
./sermon_edit.py analyze "/home/YOURNAME/Music/my recording.mp3"
```

**Todo after `analyze`:**
1. [ ] Open the file it prints: `~/sermon-edit/cache/my recording/cuts.txt`
2. [ ] Check the line `START ______` — this is where your message begins.
       If it's wrong, type the correct time in seconds (67 min 44 s = 4064).
       The printed `cand` lines show you the system's guesses with a word
       from each spot to help you pick.
3. [ ] Look at the `offtopic` CUT lines. Each has a short quote.
       - quote looks like a joke/tangent you don't want → **leave the line**
       - quote looks like real message content → **delete the line** (keeps it)
4. [ ] `silence` CUT lines are safe — leave them.
5. [ ] Save the file, then run:

```bash
./sermon_edit.py render "/home/YOURNAME/Music/my recording.mp3"
```

6. [ ] Done — find `my recording (edited).mp3` next to your original.

Shortcut: `./sermon_edit.py run "file.mp3"` does analyze + render in one go
(useful once you trust the defaults).

---

## SCENARIO 2 — Clean up a WHOLE FOLDER (100+ files)

1. [ ] Put all unedited audios in one folder, e.g. `~/Music/inbox/`
2. [ ] Run:

```bash
cd ~/sermon-edit
./sermon_edit.py batch ~/Music/inbox 2>&1 | tee batch.log
```

3. [ ] Leave it running (hours — transcription is slow; overnight for ~100 files)
4. [ ] Check progress anytime from another terminal:

```bash
./sermon_edit.py status ~/Music/inbox
```

5. [ ] Finished files appear as `name (edited).mp3` in the same folder.
       Failed files are listed as `FAILED` in the log — rerun the same
       command later, it skips everything already done.

> Tip: add `--model tiny` for a fast (lower quality) first pass.

---

## SCENARIO 3 — The auto start point is WRONG

Symptoms: output begins mid-message, or still contains worship/announcements.

1. [ ] Edit the `START` line in
       `~/sermon-edit/cache/<name>/cuts.txt` (seconds; `4064` = 67:44)
2. [ ] `./sermon_edit.py render "<file>"` — done, no re-analysis needed.

Forced known start on analyze instead:

```bash
./sermon_edit.py analyze "file.mp3" --start 4064
```

---

## SCENARIO 4 — I don't agree with an automatic cut

1. [ ] Open `~/sermon-edit/cache/<name>/cuts.txt`
2. [ ] **Delete** the `CUT ...` line → that part is kept
3. [ ] `./sermon_edit.py render "<file>"` — done.

(You can also add time by editing the numbers, but never add new lines —
the parser only understands `START` and `CUT` lines.)

---

## SCENARIO 5 — Start over / discarded my edits by mistake

```bash
./sermon_edit.py analyze "file.mp3" --force-cuts      # new cuts.txt (yours is gone)
./sermon_edit.py analyze "file.mp3" --force-transcribe # redo transcription too
rm -rf "cache/<name>"                                  # nuke everything for that file
```

---

## SCENARIO 6 — It's too slow

| Change | Effect |
|--------|--------|
| `--model tiny` | ~3× faster, worse timestamps |
| `--model base` (default) | balanced — what the defaults are tuned for |
| `--model small` | better, ~3× slower |

Transcription is the slow stage: expect **15–40 minutes per hour of audio**.

---

## Command cheat sheet

```bash
cd ~/sermon-edit

./sermon_edit.py setup                       # one-time install
./sermon_edit.py analyze "file.mp3"          # step 1: make cuts.txt
./sermon_edit.py render "file.mp3"           # step 2: make the edited mp3
./sermon_edit.py run "file.mp3"              # both steps at once
./sermon_edit.py batch /path/to/folder       # whole folder
./sermon_edit.py status /path/to/folder      # progress table

# useful flags
--start 4064        force message start (seconds)
--force-cuts        regenerate cuts.txt (throws away your edits)
--bitrate 192k      output quality (default 192k)
```

---

## cuts.txt explained

```
START 4063.75                        ← first second of audio to KEEP
CUT 10970.00 11016.00 silence        ← 46s of dead air → collapsed to 0.35s
CUT 8559.15 8660.75 offtopic "..."   ← flagged tangent — VERIFY, delete line to keep
CUT 9988.05 9988.23 filler "hmm"     ← um/uh removed
CUT 11704.30 11710.90 crowd          ← laughter/applause burst
# anything starting with # is a note, ignored
```

**Golden rule: delete a CUT line = keep that audio. Nothing else.**

---

## How it decides things (for the curious)

- **Start**: finds the longest run of dense, topically-consistent speech —
  usually the message. Candidates are printed; you confirm via `START`.
- **Silence**: if every 32 ms slice for >1.5 s is below -28 dB, no speech can
  physically be there → safe to cut.
- **Off-topic**: every 45 s of speech is embedded with a small language model
  and compared to the message's main topic. Low similarity = flagged for your
  review. Blocks that look like *another full message* are never auto-cut.
- **Output**: 12 ms fades at every cut (no clicks), noise reduction, limited
  to -0.4 dB so the MP3 never clips.
