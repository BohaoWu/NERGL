# coding:utf-8
"""Regenerate the LLM NER knowledge cache consumed by rag_method=1.

Output format matches the existing cache: "<img_id>###<ner result string>" per line.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_processing import config as cfg     # every path of the project
import os
import json
import sys
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_processing.gpt_request import GPTClient


def read_titles(txt_dir):
    items = []
    for split in ("train", "dev", "test"):
        path = os.path.join(txt_dir, split + ".txt")
        cur, toks = None, []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("IMGID:"):
                    if cur is not None:
                        items.append((cur, "".join(toks)))
                    cur, toks = line.replace("IMGID:", ""), []
                elif line.strip():
                    toks.append(line.split("\t")[0])
        if cur is not None:
            items.append((cur, "".join(toks)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt_dir", default=cfg.TXT_DIR + "/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--base_url", default=None,
                    help="an OpenAI-compatible server for an open-weight model, e.g. $LLM_BASE_URL; its key is read from $LLM_API_KEY")
    ap.add_argument("--temperature", type=float, default=None, help="unset: the provider's default sampling")
    ap.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()

    items = read_titles(args.txt_dir)
    print(f"{len(items)} titles; model={args.model}")

    done = {}
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            if "###" in line:
                k, _ = line.split("###", 1)
                done[k.strip()] = True
        print(f"resuming, {len(done)} already cached")

    todo = [(i, t) for i, t in items if i not in done]
    print(f"{len(todo)} to generate")

    client = GPTClient(gpt_model=args.model)
    client.temperature = args.temperature
    if args.base_url:
        client.gpt_client = OpenAI(base_url=args.base_url, api_key=os.environ.get("LLM_API_KEY", "none"), timeout=900)
    lock_out = open(args.out, "a", encoding="utf-8")
    failed = []

    def work(item):
        # A title whose request keeps failing is not written, so that a rerun of
        # the script (which resumes) asks for it again; it is never cached as empty.
        img_id, title = item
        for attempt in range(1, args.retries + 1):
            try:
                res = client.getNERResultStrResponseFomGPT(title)
                return img_id, (res or "").replace("\n", " ").strip()
            except Exception as e:
                print(f"  error {img_id} (attempt {attempt}/{args.retries}): {type(e).__name__}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        return img_id, None

    n = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(work, it): it for it in todo}
        for fut in as_completed(futs):
            img_id, res = fut.result()
            if res is None:
                failed.append(img_id)
                continue
            lock_out.write(f"{img_id}###{res}\n")
            lock_out.flush()
            n += 1
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}", flush=True)

    lock_out.close()
    # Kept beside the cache, whose lines data_pipe parses as img_id###result.
    with open(args.out + ".snapshots.json", "w") as f:
        json.dump(dict(client.snapshots), f, indent=2)
    print(f"Done -> {args.out}; snapshots {dict(client.snapshots)}")
    if failed:
        print(f"FAILED after retries: {len(failed)} titles; run the script again to fill them in")
        sys.exit(3)


if __name__ == "__main__":
    main()
