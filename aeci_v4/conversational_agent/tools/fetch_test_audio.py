"""Fetch real test recordings for the acoustic tests.

Sources (no API key needed):
  * Wikimedia Commons  - a small curated list of event recordings (licence recorded per file)
  * ESC-50             - extracted separately into data/esc50_extract (CC BY-NC 3.0, Piczak 2015)

Optional (needs a free key, set FREESOUND_API_KEY): Freesound previews for cues that Commons/ESC-50 lack
(explosion, more gunshots, shouting). Not run unless the key is present.

Usage:
    .venv\\Scripts\\python.exe tools\\fetch_test_audio.py            # Commons list
    .venv\\Scripts\\python.exe tools\\fetch_test_audio.py --freesound # + Freesound (needs key)

Downloaded files are data only; they are converted to 32 kHz mono WAV with ffmpeg (or soundfile/librosa).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "test_clips")
UA = "AECI-academic-test-fetcher/0.1 (academic prototype; non-commercial)"

# (local name, Commons file title, expected cue group or "negative:<why>")
COMMONS = [
    ("gunshot_9mm_commons", "File:9 mm gunshot-mike-koenig-123.wav", "gunshot"),
    ("scream_c_commons", "File:Scream-c.wav", "scream"),
    ("scream_d_commons", "File:Scream-d.wav", "scream"),
    ("scream_e_commons", "File:Scream-e.wav", "scream"),
    ("bang_bang_bang_commons", "File:Wav bang-bang-bang.wav", "impact_or_gunshot"),
    ("crowd_shouting_wrestling_commons", "File:Wikipedistas en las luchas 01.wav", "crowd_shouting"),
    # spoken WORDS only - the detector must NOT fire on someone saying the word
    ("spoken_word_gunshot_commons", "File:LL-Q1860 (eng)-Grendelkhan-gunshot.wav", "negative:spoken word"),
    ("spoken_word_fire_alarm_commons", "File:LL-Q1860 (eng)-Vealhurl-fire alarm.wav", "negative:spoken word"),
]


def _get(url, retries=4):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # rate limits -> back off
            if i == retries - 1:
                raise
            time.sleep(3 * (i + 1))
            print(f"  retry {i + 1}: {e}")


def commons_info(title):
    q = urllib.parse.urlencode({"action": "query", "titles": title, "prop": "imageinfo",
                                "iiprop": "url|extmetadata", "format": "json"})
    data = json.loads(_get("https://commons.wikimedia.org/w/api.php?" + q))
    page = next(iter(data["query"]["pages"].values()))
    ii = page["imageinfo"][0]
    meta = ii.get("extmetadata", {})
    return {"url": ii["url"], "page": ii.get("descriptionurl"),
            "license": meta.get("LicenseShortName", {}).get("value", "unknown"),
            "artist": meta.get("Artist", {}).get("value", "unknown")}


def to_wav32k(src, dst):
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "32000", dst], check=True)
    except Exception:
        import librosa
        import soundfile as sf
        y, _ = librosa.load(src, sr=32000, mono=True)
        sf.write(dst, y, 32000)


def fetch_commons(manifest):
    raw_dir = os.path.join(OUT_DIR, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    for name, title, expected in COMMONS:
        dst = os.path.join(OUT_DIR, name + ".wav")
        if os.path.exists(dst) and name in manifest:
            print("have", name)
            continue
        try:
            info = commons_info(title)
            ext = os.path.splitext(info["url"])[1] or ".wav"
            raw = os.path.join(raw_dir, name + ext)
            with open(raw, "wb") as f:
                f.write(_get(info["url"]))
            to_wav32k(raw, dst)
            manifest[name] = {"file": name + ".wav", "expected": expected, "source": "Wikimedia Commons",
                              "title": title, **info}
            print("ok  ", name, info["license"])
        except Exception as e:
            print("FAIL", name, e)
        time.sleep(1.5)


FREESOUND_QUERIES = [  # (local prefix, query, expected)
    ("explosion_fs", "explosion", "explosion"),
    ("gunshot_fs", "gunshot pistol", "gunshot"),
    ("shout_fs", "man shouting angry", "shout"),
    ("smoke_alarm_fs", "smoke alarm beep", "alarm"),
]


def fetch_freesound(manifest, per_query=3):
    key = os.environ.get("FREESOUND_API_KEY")
    if not key:
        print("FREESOUND_API_KEY not set - skipping Freesound")
        return
    for prefix, query, expected in FREESOUND_QUERIES:
        q = urllib.parse.urlencode({"query": query, "filter": 'license:"Creative Commons 0" duration:[0.5 TO 15]',
                                    "fields": "id,name,previews,license,username,url", "page_size": per_query,
                                    "token": key})
        res = json.loads(_get("https://freesound.org/apiv2/search/text/?" + q))
        for i, s in enumerate(res.get("results", [])):
            name = f"{prefix}_{i + 1}"
            raw = os.path.join(OUT_DIR, "raw", name + ".mp3")
            os.makedirs(os.path.dirname(raw), exist_ok=True)
            with open(raw, "wb") as f:
                f.write(_get(s["previews"]["preview-hq-mp3"]))
            to_wav32k(raw, os.path.join(OUT_DIR, name + ".wav"))
            manifest[name] = {"file": name + ".wav", "expected": expected, "source": "Freesound",
                              "title": s["name"], "page": s["url"], "license": s["license"], "artist": s["username"]}
            print("ok  ", name, s["name"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freesound", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    mpath = os.path.join(OUT_DIR, "manifest.json")
    manifest = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else {}
    fetch_commons(manifest)
    if a.freesound:
        fetch_freesound(manifest)
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"{len(manifest)} clips in {mpath}")


if __name__ == "__main__":
    sys.exit(main())
