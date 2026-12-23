import concurrent.futures, os, pathlib, requests, sys, time

url, path = sys.argv[1:]
path = pathlib.Path(path)
parts = path.with_suffix(path.suffix + ".parts")
parts.mkdir(exist_ok=True)
r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
r.raise_for_status()
assert r.status_code == 206
total = int(r.headers["Content-Range"].split("/")[-1])
chunk = 4 * 1024**2
url = r.url
session = requests.Session()
session.trust_env = False
existing = path.stat().st_size if path.exists() else 0
# Copy only complete chunks from interrupted sequential transfer.
if existing:
    with path.open("rb") as f:
        for i in range(existing // chunk):
            p = parts / str(i)
            if not p.exists():
                p.write_bytes(f.read(chunk))
            else:
                f.seek(chunk, 1)


def one(i):
    start = i * chunk
    end = min(total, start + chunk) - 1
    p = parts / str(i)
    partial = parts / (str(i) + ".partial")
    if p.exists() and p.stat().st_size == end - start + 1:
        return
    for retry in range(100):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == end - start + 1:
                partial.replace(p)
                return
            with session.get(
                url,
                headers={"Range": f"bytes={start + offset}-{end}"},
                timeout=(30, 60),
                stream=True,
            ) as r:
                r.raise_for_status()
                assert r.status_code == 206 and r.headers["Content-Range"].startswith(
                    f"bytes {start + offset}-{end}/"
                )
                with partial.open("ab") as f:
                    for block in r.iter_content(65536):
                        f.write(block)
            assert partial.stat().st_size == end - start + 1
            partial.replace(p)
            print("downloaded", i, flush=True)
            return
        except Exception as e:
            print("retry", i, type(e).__name__, flush=True)
            time.sleep(min(5, retry + 1))
    raise RuntimeError(i)


with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(one, range((total + chunk - 1) // chunk)))
with path.with_suffix(path.suffix + ".complete").open("wb") as f:
    for i in range((total + chunk - 1) // chunk):
        f.write((parts / str(i)).read_bytes())
path.with_suffix(path.suffix + ".complete").replace(path)
print("COMPLETE", str(path), total, flush=True)
