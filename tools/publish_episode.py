#!/usr/bin/env python3
"""Radar AI-Agent Podcast: genera una puntata con Piper e aggiorna il feed RSS.

Uso:
  python3 tools/publish_episode.py --text testo.txt --date 2026-12-15 \
      --title "Radar AI-Agent – 15.12.2026" --summary "Tre righe di sommario" \
      --model /percorso/it_IT-paola-medium.onnx

Lo script va lanciato dalla radice del repository. Poi: git add, commit, push.
"""
import argparse, datetime as dt, email.utils, json, os, subprocess, sys, tempfile
from xml.sax.saxutils import escape

BASE_URL = "https://ar1967ch.github.io/radar-ai-podcast"
KEEP = 60  # puntate conservate nel feed e nel repository

SHOW = {
    "title": "Radar AI-Agent – Podcast",
    "author": "Colonnello Alessandro Rappazzo",
    "description": ("Versione audio della newsletter quotidiana Radar AI-Agent: "
                    "agenti IA, uso pratico di Claude, ricerca e IA locale su Mac. "
                    "Voce sintetica Piper (it_IT-paola-medium), generata automaticamente."),
    "language": "it",
}


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def synth(text_path, model, mp3_path):
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "ep.wav")
        with open(text_path, "rb") as f:
            run([sys.executable, "-m", "piper", "-m", model, "-f", wav,
                 "--sentence-silence", "0.35"], stdin=f)
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", wav, "-ac", "1",
             "-ar", "22050", "-codec:a", "libmp3lame", "-b:a", "64k", mp3_path])
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", mp3_path],
        check=True, capture_output=True, text=True).stdout.strip())
    return int(round(dur))


def hms(s):
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def write_feed(episodes):
    now = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc))
    items = []
    for e in episodes:
        items.append(f"""    <item>
      <title>{escape(e['title'])}</title>
      <description>{escape(e['summary'])}</description>
      <itunes:summary>{escape(e['summary'])}</itunes:summary>
      <enclosure url="{BASE_URL}/episodes/{e['file']}" length="{e['bytes']}" type="audio/mpeg"/>
      <guid isPermaLink="false">radar-ai-agent-{e['date']}</guid>
      <pubDate>{e['pubDate']}</pubDate>
      <itunes:duration>{hms(e['seconds'])}</itunes:duration>
      <itunes:explicit>false</itunes:explicit>
    </item>""")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>{escape(SHOW['title'])}</title>
    <link>{BASE_URL}/</link>
    <atom:link href="{BASE_URL}/feed.xml" rel="self" type="application/rss+xml"/>
    <language>{SHOW['language']}</language>
    <description>{escape(SHOW['description'])}</description>
    <itunes:author>{escape(SHOW['author'])}</itunes:author>
    <itunes:owner><itunes:name>{escape(SHOW['author'])}</itunes:name></itunes:owner>
    <itunes:image href="{BASE_URL}/cover.jpg"/>
    <itunes:category text="Technology"/>
    <itunes:explicit>false</itunes:explicit>
    <itunes:block>Yes</itunes:block>
    <lastBuildDate>{now}</lastBuildDate>
{chr(10).join(items)}
  </channel>
</rss>
"""
    with open("feed.xml", "w", encoding="utf-8") as f:
        f.write(xml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--date", required=True, help="AAAA-MM-GG (data di Zurigo)")
    ap.add_argument("--title", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()

    os.makedirs("episodes", exist_ok=True)
    fname = f"radar-ai-agent_{a.date}.mp3"
    mp3 = os.path.join("episodes", fname)
    seconds = synth(a.text, a.model, mp3)

    db_path = "episodes.json"
    eps = json.load(open(db_path, encoding="utf-8")) if os.path.exists(db_path) else []
    eps = [e for e in eps if e["date"] != a.date]  # una puntata per giorno: rifà se ripetuta
    eps.append({
        "date": a.date, "title": a.title, "summary": a.summary, "file": fname,
        "bytes": os.path.getsize(mp3), "seconds": seconds,
        "pubDate": email.utils.format_datetime(dt.datetime.now(dt.timezone.utc)),
    })
    eps.sort(key=lambda e: e["date"], reverse=True)
    for old in eps[KEEP:]:
        p = os.path.join("episodes", old["file"])
        if os.path.exists(p):
            os.remove(p)
    eps = eps[:KEEP]
    json.dump(eps, open(db_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_feed(eps)
    print(f"OK {fname}: {hms(seconds)}, {os.path.getsize(mp3)} byte; puntate nel feed: {len(eps)}")


if __name__ == "__main__":
    main()
