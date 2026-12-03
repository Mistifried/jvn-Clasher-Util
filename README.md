# jvn's Clasher Util

clash royale bot stuff that runs on a mac through iphone mirroring. it reads the screen, figures out what's going on, and taps.

two things in here:

- **hog 2.6 bot** (`clasher/`) - plays training camp matches. there's an x-bow deck too
- **merge tactics bot** (`clasher/mt/`) - plays merge tactics with a golden knight + 4 ace comp

just a personal project, expect rough edges.

## setup

mac only (uses quartz + apple's vision for screen grabs and ocr).

```bash
pip install -r requirements.txt
```

unit detection uses [KataCR](https://github.com/wty-yy/KataCR) (MIT). clone it into `vendor/KataCR`
and drop its two yolov8 detector weights in `vendor/models/`:

```
vendor/
  KataCR/
  models/
    detector1_v0.7.13.pt
    detector2_v0.7.13.pt
```

then open iphone mirroring with the game up and give your terminal screen recording + accessibility permissions.

## run

```bash
python3 -m clasher.run --matches 3          # hog 2.6, training camp
python3 -m clasher.mt.run --matches 3       # merge tactics
python3 -m clasher.observe                  # watch yourself play and log it
```

merge tactics also wants a screenshot of an empty bench at `data/mt/bench_empty.png`, not included since it had other players' names on it. grab your own.

## layout

```
clasher/        main bot (screen, ocr, detector, tracker, playbook, run loop)
clasher/mt/     merge tactics bot
tools/          one-off scripts (pro video analysis)
data/           card templates the bot matches against
```

logs, screenshots and learned stuff get written to `data/` and stay out of git.

## license

MIT
