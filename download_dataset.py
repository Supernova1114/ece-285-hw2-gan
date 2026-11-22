import os
import csv
import random
import time
import argparse
from concurrent.futures import ThreadPoolExecutor

DATASET = "steubk/wikiart"


def load_token():
    f = open(".env/kaggle_api")
    token = f.read().strip()
    f.close()
    os.environ["KAGGLE_API_TOKEN"] = token


def read_filenames(csv_path, style):
    names = []
    f = open(csv_path, newline="", encoding="utf-8")
    reader = csv.DictReader(f)
    for row in reader:
        name = row["filename"]
        if style is None or name.split("/")[0] == style:
            names.append(name)
    f.close()
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_images", type=int, default=5000)
    parser.add_argument("--style", type=str, default=None)
    parser.add_argument("--out", type=str, default="data/wikiart")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    load_token()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "classes.csv")
    if not os.path.exists(csv_path):
        print("downloading classes.csv")
        api.dataset_download_file(DATASET, "classes.csv", path=args.out, unzip=True)

    names = read_filenames(csv_path, args.style)
    print("found", len(names), "images")
    if len(names) == 0:
        return

    random.seed(args.seed)
    random.shuffle(names)
    names = names[:args.num_images]

    todo = []
    for name in names:
        if not os.path.exists(os.path.join(args.out, name)):
            todo.append(name)
    print("downloading", len(todo), "images,", len(names) - len(todo), "already present")

    count = [0]

    def download(name):
        wait = 5
        for attempt in range(8):
            try:
                api.dataset_download_file(DATASET, name, path=args.out, unzip=True)
                break
            except Exception as e:
                if "429" in str(e) and attempt < 7:
                    time.sleep(wait + random.random() * wait)
                    wait = min(wait * 2, 120)
                else:
                    print("failed", name, e)
                    break
        count[0] += 1
        if count[0] % 100 == 0:
            print(count[0], "/", len(todo))

    pool = ThreadPoolExecutor(max_workers=args.workers)
    for name in todo:
        pool.submit(download, name)
    pool.shutdown(wait=True)
    print("done")


if __name__ == "__main__":
    main()
