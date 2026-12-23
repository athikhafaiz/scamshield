import argparse
import io
import zipfile
from pathlib import Path
import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS = {
    "sms": {
        "url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "out_dir": RAW_DIR / "sms",
        "check_file": "SMSSpamCollection",
    },
    "phiusiil": {
        "url": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        "out_dir": RAW_DIR / "phiusiil",
        "check_file": "PhiUSIIL_Phishing_URL_Dataset.csv",
    },
    "tranco": {
        "url": "https://tranco-list.eu/top-1m.csv.zip",
        "out_dir": RAW_DIR / "tranco",
        "check_file": "top-1m.csv",
    },
}


def fetch_zip(name: str, cfg: dict, force: bool = False) -> None:
    out_dir: Path = cfg["out_dir"]
    expected = out_dir / cfg["check_file"]

    if expected.exists() and not force:
        print(f"[skip] {name} already exists at {expected}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {name} from {cfg['url']} ...")

    headers = {"User-Agent": "scamshield-data-loader/1.0"}
    resp = requests.get(cfg["url"], headers=headers, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(out_dir)

    print(f"[done] extracted {name} -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw datasets for ScamShield.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    args = parser.parse_args()

    for name, cfg in DATASETS.items():
        try:
            fetch_zip(name, cfg, force=args.force)
        except requests.RequestException as err:
            print(f"[error] failed to download {name}: {err}")
            print(f"        you can download it manually from: {cfg['url']}")


if __name__ == "__main__":
    main()