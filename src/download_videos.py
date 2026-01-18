from __future__ import annotations
from pathlib import Path
import argparse
import csv
import sys
import time
import requests
import re

BASE_DIR = Path(__file__).resolve().parents[1]
VIDEOS_DIR = BASE_DIR / "data" / "videos"

def safe_filename(name: str) -> str:
    keep = [c for c in name if c.isalnum() or c in ("-", "_", ".")]
    out = "".join(keep).strip(".")
    return out or f"video_{int(time.time())}.mp4"

def download_file(url: str, dest: Path, timeout: int = 30, headers: dict | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Set a friendly default User-Agent; some CDNs block generic clients
    req_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        )
    }
    if headers:
        req_headers.update(headers)
    # Wikimedia often expects a Referer from commons
    if "upload.wikimedia.org" in url:
        req_headers.setdefault("Referer", "https://commons.wikimedia.org/")

    with requests.get(url, stream=True, timeout=timeout, headers=req_headers) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dest, "wb") as f:
            downloaded = 0
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
        # basic sanity check
        if total and dest.stat().st_size < max(1024, total // 10):
            raise RuntimeError(f"Downloaded size too small: {dest.stat().st_size} bytes")

def resolve_commons_original(url: str) -> str | None:
    """If given a Wikimedia Commons file page or File: title, return direct original URL."""
    title = None
    if url.startswith("File:"):
        title = url
    elif "commons.wikimedia.org" in url and "/wiki/" in url:
        # Expect /wiki/File:...
        try:
            part = url.split("/wiki/")[-1]
            # Decode minimal percent encodings and underscores handling isn't needed for API
            if not part.startswith("File:"):
                return None
            title = part
        except Exception:
            return None
    if not title:
        return None
    api = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url",
        "format": "json",
    }
    try:
        r = requests.get(api, params=params, timeout=20, headers={
            "User-Agent": "athlete-injury-predictor/1.0 (training script)",
        })
        r.raise_for_status()
        data = r.json()
        pages = data.get("query", {}).get("pages", {})
        for _, page in pages.items():
            infos = page.get("imageinfo", [])
            if infos:
                return infos[0].get("url")
    except Exception:
        pass
    # Fallback: Special:FilePath redirect to original file
    if title and title.startswith("File:"):
        filename = title.split(":", 1)[1]
        return f"https://commons.wikimedia.org/wiki/Special:FilePath/{filename}"
    return None

def main() -> int:
    p = argparse.ArgumentParser(description="Download sport videos from a CSV manifest.")
    p.add_argument("--manifest", default=str(BASE_DIR / "data" / "video_manifest.csv"), help="CSV with columns: sport,url,filename(optional)")
    p.add_argument("--allowed-ext", default=".mp4,.mov,.m4v,.avi,.webm,.ogv", help="Comma-separated allowed extensions")
    args = p.parse_args()

    allowed = {e.strip().lower() for e in args.allowed_ext.split(",") if e.strip()}

    mpath = Path(args.manifest)
    if not mpath.exists():
        print(f"Manifest not found: {mpath}\nCopy sample from data/video_manifest.sample.csv and edit it.")
        return 2

    rows = []
    with open(mpath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sport = (row.get("sport") or "").strip().lower()
            url = (row.get("url") or "").strip()
            fname = (row.get("filename") or "").strip()
            if not sport or not url:
                continue
            # Resolve Wikimedia Commons file pages to direct URLs
            resolved = resolve_commons_original(url)
            if resolved:
                url = resolved
            if not fname:
                # derive from url path
                fname = safe_filename(Path(url).name or f"{sport}_{int(time.time())}.mp4")
            # if URL has an allowed extension, make the filename match it
            url_ext = Path(Path(url).name).suffix.lower()
            fname_ext = Path(fname).suffix.lower()
            if url_ext in allowed and fname_ext not in allowed:
                stem = Path(fname).stem
                fname = safe_filename(f"{stem}{url_ext}")
            if Path(fname).suffix.lower() not in allowed:
                print(f"Skipping (ext not allowed): {url}")
                continue
            rows.append((sport, url, fname))

    if not rows:
        print("No valid rows found in manifest.")
        return 3

    ok, fail = 0, 0
    for sport, url, fname in rows:
        dest = VIDEOS_DIR / sport / fname
        try:
            print(f"Downloading → {sport}/{fname}\n  {url}")
            download_file(url, dest)
            print(f"Saved: {dest}")
            ok += 1
        except Exception as ex:
            print(f"Failed: {url} → {ex}")
            fail += 1

    print(f"Done. Success: {ok}, Failed: {fail}")
    return 0 if fail == 0 else 4

if __name__ == "__main__":
    sys.exit(main())
