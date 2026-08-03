"""
_chunk_dl_av.py — 多线程分块并行下载 RRWNet RITE 权重（绕过单连接限速）。
下载完成后拼接为 python/weights/rrwnet_RITE_1.pth 并校验大小。
临时脚本，下载成功后删除。
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://github.com/j-morano/rrwnet/releases/download/weights/rrwnet_RITE_1.pth"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "weights", "rrwnet_RITE_1.pth")
TMP = os.path.join(HERE, "weights", "_chunks")
TOTAL = 248304547          # release API 给出的精确大小
CHUNK = 4 * 1024 * 1024    # 4MB 每块
WORKERS = 8                # 并行连接数

os.makedirs(TMP, exist_ok=True)


def dl_part(i, start, end):
    part = os.path.join(TMP, f"part_{i:04d}")
    if os.path.exists(part) and os.path.getsize(part) == (end - start + 1):
        return i, True  # 已存在且完整，跳过
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                f.write(r.read())
            return i, True
        except Exception as e:
            if attempt == 3:
                return i, False
            time.sleep(3)
    return i, False


def main():
    n = (TOTAL + CHUNK - 1) // CHUNK
    ranges = []
    for i in range(n):
        s = i * CHUNK
        e = min(s + CHUNK, TOTAL) - 1
        ranges.append((i, s, e))

    t0 = time.time()
    done = 0
    ok = True
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(dl_part, i, s, e) for (i, s, e) in ranges]
        for f in futs:
            i, good = f.result()
            done += 1
            if not good:
                ok = False
                print(f"[FAIL] chunk {i}", flush=True)
            if done % 8 == 0 or done == n:
                mb = sum(os.path.getsize(os.path.join(TMP, f"part_{j:04d}"))
                         for j in range(done) if os.path.exists(os.path.join(TMP, f"part_{j:04d}")))
                print(f"[progress] {done}/{n} chunks, ~{mb/1e6:.1f}MB, {time.time()-t0:.0f}s",
                      flush=True)

    if not ok:
        print("[RESULT] some chunks failed; abort concat", flush=True)
        sys.exit(2)

    # 拼接（严格按块序）
    with open(OUT, "wb") as out:
        for i in range(n):
            part = os.path.join(TMP, f"part_{i:04d}")
            with open(part, "rb") as f:
                out.write(f.read())
    sz = os.path.getsize(OUT)
    print(f"[RESULT] concat done, size={sz}, expected={TOTAL}, match={sz==TOTAL}",
          flush=True)
    # 清理分块
    for i in range(n):
        try:
            os.remove(os.path.join(TMP, f"part_{i:04d}"))
        except Exception:
            pass
    try:
        os.rmdir(TMP)
    except Exception:
        pass
    sys.exit(0 if sz == TOTAL else 3)


if __name__ == "__main__":
    main()
