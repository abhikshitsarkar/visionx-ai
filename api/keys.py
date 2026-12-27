"""Manage API keys for the VisionX AI API. Keys are shown ONCE when created; only a hash is stored.

    python -m api.keys create "Customer name" --daily-limit 500
    python -m api.keys list
    python -m api.keys revoke vx_ab12cd

Never put keys in code, chat messages or git. Store the keys file outside the code folder in
production (set VISIONX_KEYS_FILE).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import time
from pathlib import Path

KEYS_FILE = Path(os.environ.get("VISIONX_KEYS_FILE", "api_keys.json"))


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def load() -> dict:
    return json.loads(KEYS_FILE.read_text()) if KEYS_FILE.exists() else {}


def save(data: dict) -> None:
    tmp = KEYS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(KEYS_FILE)
    try:
        os.chmod(KEYS_FILE, 0o600)
    except OSError:
        pass


def create(name: str, daily_limit: int) -> str:
    key = "vx_" + secrets.token_urlsafe(32)
    data = load()
    data[digest(key)] = {"id": key[:9], "name": name, "daily_limit": daily_limit,
                         "created": int(time.time()), "active": True}
    save(data)
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("name")
    c.add_argument("--daily-limit", type=int, default=100)
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("key_id", help="the short id shown by list, e.g. vx_ab12cd")
    args = ap.parse_args()
    if args.cmd == "create":
        key = create(args.name, args.daily_limit)
        print("New API key (copy it now, it will not be shown again):")
        print(key)
    elif args.cmd == "list":
        for info in load().values():
            state = "active" if info["active"] else "revoked"
            print(f"{info['id']}  {info['name']}  {info['daily_limit']}/day  {state}")
    else:
        data = load()
        hit = [h for h, i in data.items() if i["id"] == args.key_id]
        if not hit:
            raise SystemExit("No key with that id.")
        for h in hit:
            data[h]["active"] = False
        save(data)
        print("Revoked.")


if __name__ == "__main__":
    main()
