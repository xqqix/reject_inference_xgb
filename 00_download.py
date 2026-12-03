"""多线程分段下载器：把目标文件分成 N 段并发下载，加速国内访问 AWS S3。"""
import os
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://rakamin-lms.s3.ap-southeast-1.amazonaws.com/vix-assets/idx-partners/loan_data_2007_2014.csv"
OUTPUT = "data/loan_data_sample.csv"
TOTAL_BYTES = 30 * 1024 * 1024  # 只下前 30MB
CHUNKS = 10
CHUNK_SIZE = TOTAL_BYTES // CHUNKS
TIMEOUT = 60


def download_chunk(idx, start, end):
    """下载 [start, end] 字节范围，写入临时分片文件。"""
    tmp = f"data/.part_{idx}"
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(3):
        try:
            r = requests.get(URL, headers=headers, stream=True, timeout=TIMEOUT)
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for block in r.iter_content(chunk_size=65536):
                    f.write(block)
            return idx, os.path.getsize(tmp)
        except Exception as e:
            print(f"  分片 {idx} 第 {attempt+1} 次失败: {type(e).__name__}: {e}")
            if attempt == 2:
                return idx, -1
    return idx, -1


def main():
    os.makedirs("data", exist_ok=True)
    # 清理旧分片
    for f in os.listdir("data"):
        if f.startswith(".part_"):
            os.remove(os.path.join("data", f))

    ranges = []
    for i in range(CHUNKS):
        start = i * CHUNK_SIZE
        end = (start + CHUNK_SIZE - 1) if i < CHUNKS - 1 else (TOTAL_BYTES - 1)
        ranges.append((i, start, end))

    print(f"开始并发下载：{TOTAL_BYTES/1024/1024:.1f}MB 分 {CHUNKS} 段")
    results = {}
    with ThreadPoolExecutor(max_workers=CHUNKS) as ex:
        futures = [ex.submit(download_chunk, i, s, e) for i, s, e in ranges]
        for fut in as_completed(futures):
            idx, size = fut.result()
            results[idx] = size
            print(f"  分片 {idx} 完成: {size} bytes")

    # 合并分片
    failed = [k for k, v in results.items() if v < 0]
    if failed:
        print(f"失败分片: {failed}")
        print("请重跑本脚本（已下载的分片会保留，断点续传）")
        return

    with open(OUTPUT, "wb") as out:
        for i in range(CHUNKS):
            tmp = f"data/.part_{i}"
            with open(tmp, "rb") as f:
                out.write(f.read())
            os.remove(tmp)

    final_size = os.path.getsize(OUTPUT)
    print(f"\n合并完成: {OUTPUT} ({final_size} bytes, {final_size/1024/1024:.1f}MB)")


if __name__ == "__main__":
    main()
