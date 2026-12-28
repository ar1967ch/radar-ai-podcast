#!/usr/bin/env python3
"""Radar AI-Agent Podcast: genera una puntata e aggiorna il feed RSS.

Voce abituale: Pocket TTS (Kyutai), modello italian_24l, voce «giovanni».
  pip install "pocket-tts==4.0.1" "tokenizers<0.23"
  python3 tools/publish_episode.py --text testo.txt --date 2026-12-15 \
      --title "Radar AI-Agent – 15.12.2026" --summary "Tre righe di sommario"

Voce di riserva: Piper, it_IT-paola-medium.
  pip install piper-tts
  ... stessi argomenti, più --engine piper --model /percorso/it_IT-paola-medium.onnx

Con --only-audio file.mp3 genera solo l'audio, senza toccare il feed.

Lo script va lanciato dalla radice del repository. Poi: git add, commit, push.
"""
import argparse, datetime as dt, email.utils, json, os, re, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from xml.sax.saxutils import escape

BASE_URL = "https://ar1967ch.github.io/radar-ai-podcast"
KEEP = 60  # puntate conservate nel feed e nel repository

# Un canale = una cartella con feed.xml, episodes.json, episodes/ e cover.jpg.
# «radar» sta nella radice del repository (indirizzo storico del feed).
CHANNELS = {
    "radar": {
        "dir": "",
        "prefix": "radar-ai-agent",
        "title": "Radar AI-Agent – Podcast",
        "author": "Colonnello Alessandro Rappazzo",
        "description": ("Versione audio della newsletter quotidiana Radar AI-Agent: "
                        "agenti IA, uso pratico di Claude, ricerca e IA locale su Mac. "
                        "Voce sintetica, generata automaticamente."),
        "category": "Technology",
        "language": "it",
    },
    "corea": {
        "dir": "corea",
        "prefix": "corea",
        "title": "Corea – Podcast",
        "author": "Colonnello Alessandro Rappazzo",
        "description": ("Sintesi audio della Newsletter Corea, il martedì e il venerdì: "
                        "geopolitica della penisola coreana, presenza svizzera a Panmunjom, "
                        "tecnologia, economia e cultura della Corea del Sud. "
                        "Voce sintetica, generata automaticamente."),
        "category": "News",
        "language": "it",
    },
}


def channel_path(ch, *parts):
    return os.path.join(ch["dir"], *parts) if ch["dir"] else os.path.join(*parts)


def channel_url(ch):
    return f"{BASE_URL}/{ch['dir']}" if ch["dir"] else BASE_URL


# Scarica i modelli solo da huggingface.co e us.aws.cdn.hf.co, i domini consentiti.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

POCKET_LANGUAGE = "italian_24l"
POCKET_VOICE = "giovanni"
PARAGRAPH_PAUSE = 0.85  # secondi tra un paragrafo e l'altro
# Parole che la voce legge male, scritte come vanno pronunciate.
PRONUNCIATION = {
    "Claude": "Clod",
    "Radar AI-Agent": "Radar Ei Ai Eigent",
    "KFK": "Cappa Effe Cappa",
}
# Lettere al secondo di una lettura normale: fuori da qui il paragrafo si rigenera,
# perché di solito il modello ha saltato o ripetuto qualcosa.
RATE_MIN, RATE_MAX = 10.0, 20.0

_tts = None


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def respell(text):
    for word, spoken in PRONUNCIATION.items():
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", spoken, text)
    return text


def pocket_init():
    global _tts
    import torch
    torch.set_num_threads(1)
    from pocket_tts import TTSModel
    model = TTSModel.load_model(language=POCKET_LANGUAGE)
    _tts = model, model.get_state_for_audio_prompt(POCKET_VOICE)


def pocket_paragraph(job):
    """Legge un paragrafo; se il ritmo non torna, riprova e tiene la lettura migliore."""
    import numpy as np
    import torch
    index, text = job
    model, voice = _tts
    middle = (RATE_MIN + RATE_MAX) / 2
    best = None
    for attempt in range(3):
        torch.manual_seed(1000 * attempt + index)
        audio = model.generate_audio(voice, text).numpy()
        loud = np.flatnonzero(np.abs(audio) > 0.01)
        if not loud.size:
            continue
        margin = int(0.05 * model.sample_rate)
        audio = audio[max(0, loud[0] - margin):loud[-1] + margin]
        rate = len(text) / (len(audio) / model.sample_rate)
        if best is None or abs(rate - middle) < abs(best[0] - middle):
            best = rate, audio
        if RATE_MIN <= rate <= RATE_MAX:
            break
    if best is None:
        raise RuntimeError(f"Paragrafo {index + 1}: nessun audio generato")
    if not RATE_MIN <= best[0] <= RATE_MAX:
        print(f"ATTENZIONE paragrafo {index + 1}: ritmo insolito "
              f"({best[0]:.1f} lettere al secondo), da riascoltare", file=sys.stderr)
    return best[1], model.sample_rate


def pocket_wav(text_path, wav):
    import numpy as np
    import scipy.io.wavfile
    with open(text_path, encoding="utf-8") as f:
        text = respell(f.read())
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        raise SystemExit("Il testo è vuoto")
    workers = min(4, os.cpu_count() or 1, len(paragraphs))
    with ProcessPoolExecutor(workers, initializer=pocket_init) as pool:
        parts = list(pool.map(pocket_paragraph, enumerate(paragraphs)))
    rate = parts[0][1]
    pause = np.zeros(int(PARAGRAPH_PAUSE * rate), dtype=np.float32)
    audio = np.concatenate([x for part, _ in parts for x in (part, pause)])
    scipy.io.wavfile.write(wav, rate, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


def piper_wav(text_path, model, wav):
    with open(text_path, "rb") as f:
        run([sys.executable, "-m", "piper", "-m", model, "-f", wav,
             "--sentence-silence", "0.35"], stdin=f)


def synth(text_path, mp3_path, engine, model):
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "ep.wav")
        if engine == "piper":
            piper_wav(text_path, model, wav)
        else:
            pocket_wav(text_path, wav)
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", wav,
             "-af", "loudnorm=I=-16:TP=-1.5", "-ac", "1", "-ar", "44100",
             "-codec:a", "libmp3lame", "-b:a", "96k", mp3_path])
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", mp3_path],
        check=True, capture_output=True, text=True).stdout.strip())
    return int(round(dur))


def hms(s):
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def write_feed(episodes, ch):
    url = channel_url(ch)
    now = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc))
    items = []
    for e in episodes:
        items.append(f"""    <item>
      <title>{escape(e['title'])}</title>
      <description>{escape(e['summary'])}</description>
      <itunes:summary>{escape(e['summary'])}</itunes:summary>
      <enclosure url="{url}/episodes/{e['file']}" length="{e['bytes']}" type="audio/mpeg"/>
      <guid isPermaLink="false">{ch['prefix']}-{e['date']}</guid>
      <pubDate>{e['pubDate']}</pubDate>
      <itunes:duration>{hms(e['seconds'])}</itunes:duration>
      <itunes:explicit>false</itunes:explicit>
    </item>""")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>{escape(ch['title'])}</title>
    <link>{url}/</link>
    <atom:link href="{url}/feed.xml" rel="self" type="application/rss+xml"/>
    <language>{ch['language']}</language>
    <description>{escape(ch['description'])}</description>
    <itunes:author>{escape(ch['author'])}</itunes:author>
    <itunes:owner><itunes:name>{escape(ch['author'])}</itunes:name></itunes:owner>
    <itunes:image href="{url}/cover.jpg"/>
    <itunes:category text="{ch['category']}"/>
    <itunes:explicit>false</itunes:explicit>
    <itunes:block>Yes</itunes:block>
    <lastBuildDate>{now}</lastBuildDate>
{chr(10).join(items)}
  </channel>
</rss>
"""
    with open(channel_path(ch, "feed.xml"), "w", encoding="utf-8") as f:
        f.write(xml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--date", help="AAAA-MM-GG (data di Zurigo)")
    ap.add_argument("--title")
    ap.add_argument("--summary")
    ap.add_argument("--engine", choices=["pocket", "piper"], default="pocket")
    ap.add_argument("--model", help="file .onnx, solo con --engine piper")
    ap.add_argument("--only-audio", metavar="MP3", help="genera solo questo MP3 di prova")
    ap.add_argument("--channel", choices=sorted(CHANNELS), default="radar",
                    help="canale: radar (radice del repository) o corea (cartella corea/)")
    a = ap.parse_args()
    ch = CHANNELS[a.channel]
    if a.engine == "piper" and not a.model:
        ap.error("--engine piper richiede --model")
    if a.only_audio:
        print(f"OK {a.only_audio}: {hms(synth(a.text, a.only_audio, a.engine, a.model))}")
        return
    if not (a.date and a.title and a.summary):
        ap.error("servono --date, --title e --summary")

    ep_dir = channel_path(ch, "episodes")
    os.makedirs(ep_dir, exist_ok=True)
    fname = f"{ch['prefix']}_{a.date}.mp3"
    mp3 = os.path.join(ep_dir, fname)
    seconds = synth(a.text, mp3, a.engine, a.model)

    db_path = channel_path(ch, "episodes.json")
    eps = json.load(open(db_path, encoding="utf-8")) if os.path.exists(db_path) else []
    eps = [e for e in eps if e["date"] != a.date]  # una puntata per giorno: rifà se ripetuta
    eps.append({
        "date": a.date, "title": a.title, "summary": a.summary, "file": fname,
        "bytes": os.path.getsize(mp3), "seconds": seconds,
        "pubDate": email.utils.format_datetime(dt.datetime.now(dt.timezone.utc)),
    })
    eps.sort(key=lambda e: e["date"], reverse=True)
    for old in eps[KEEP:]:
        p = os.path.join(ep_dir, old["file"])
        if os.path.exists(p):
            os.remove(p)
    eps = eps[:KEEP]
    json.dump(eps, open(db_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_feed(eps, ch)
    print(f"OK {fname}: {hms(seconds)}, {os.path.getsize(mp3)} byte; puntate nel feed: {len(eps)}")


if __name__ == "__main__":
    main()
