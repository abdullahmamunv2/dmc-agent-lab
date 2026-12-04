"""Download the two Zenodo records and verify every file (PLAN §13).

    .venv/bin/python -I src/fetch_data.py            # download what is missing, then verify all 6 files
    .venv/bin/python -I src/fetch_data.py --verify   # no download: verify the local files only

Files: SpectroFood_dataset.csv (record 8362947) -> $DATA_DIR/ ; Mushroom_1..5.mat (record 10302438,
about 10.3 GB) -> $DATA_DIR/cubes/. Default DATA_DIR is data/. Each file must match BOTH the MD5 that the
Zenodo API publishes and the SHA-256 committed in checksums/inputs.csv; any mismatch is a hard failure.
Downloads resume (HTTP Range) from a .part file. If the Zenodo API cannot be reached, the copies of the
records saved in checksums/zenodo_record_<id>.json are used for the published MD5s.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import hashlib, json, time, urllib.request

RECORDS = {"8362947": ["SpectroFood_dataset.csv"],
           "10302438": [f"Mushroom_{k}.mat" for k in range(1, 6)]}


def record(rid):
    saved = os.path.join(C.ROOT, "checksums", f"zenodo_record_{rid}.json")
    try:
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{rid}", timeout=30) as r:
            rec = json.load(r)
        src = "zenodo api"
    except Exception as e:                                   # offline: fall back to the committed copy
        print(f"Zenodo API not reachable for {rid} ({e}); using {saved}", flush=True)
        rec = json.load(open(saved))
        src = "committed copy"
    return {f["key"]: f for f in rec["files"]}, src


def hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 23), b""):
            md5.update(b); sha.update(b)
    return md5.hexdigest(), sha.hexdigest()


def download(url, dest, size):
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    while have < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as fh:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    fh.write(b)
                    have += len(b)
                    print(f"RUN_PROGRESS {have >> 20}/{size >> 20} MB", flush=True)
        except Exception as e:
            print(f"interrupted at {have} bytes ({e}); resuming in 10 s", flush=True)
            time.sleep(10)
    os.replace(part, dest)


def main():
    verify_only = "--verify" in sys.argv
    exp = C.expected_checksums()
    ok, rows = 0, []
    for rid, names in RECORDS.items():
        files, src = record(rid)
        for name in names:
            f = files[name]
            zmd5 = f["checksum"].split(":", 1)[-1]
            dest = C.data_path(name)
            if not os.path.exists(dest):
                if verify_only:
                    raise SystemExit(f"missing {dest}")
                url = f["links"].get("self") or f"https://zenodo.org/records/{rid}/files/{name}?download=1"
                print(f"downloading {name} ({f['size']} bytes) from {url}", flush=True)
                download(url, dest, int(f["size"]))
            size = os.path.getsize(dest)
            md5, sha = hashes(dest)
            good = size == int(f["size"]) == exp[name][0] and md5 == zmd5 == exp[name][2] and sha == exp[name][1]
            print(f"{name}: bytes {size} md5 {md5} (zenodo {zmd5}, {src}) sha256 {sha} -> {'OK' if good else 'MISMATCH'}",
                  flush=True)
            rows.append({"file": name, "record": rid, "md5": md5, "zenodo_md5": zmd5, "sha256": sha, "ok": good,
                         "md5_source": src})
            if not good:
                raise SystemExit(f"checksum mismatch for {name}")
            ok += 1
    os.makedirs(C.OUTPUTS, exist_ok=True)
    json.dump(rows, open(os.path.join(C.OUTPUTS, "fetch_verification.json"), "w"), indent=1)
    C.write_run_files({"n_files_verified": ok, "n_files_expected": 6})


if __name__ == "__main__":
    main()
