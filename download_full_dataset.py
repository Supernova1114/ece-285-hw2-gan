import os
import argparse

DATASET = "steubk/wikiart"


def load_token():
    f = open(".env/kaggle_api")
    token = f.read().strip()
    f.close()
    os.environ["KAGGLE_API_TOKEN"] = token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/wikiart")
    parser.add_argument("--keep_zip", action="store_true")
    args = parser.parse_args()

    load_token()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    os.makedirs(args.out, exist_ok=True)
    print("downloading full dataset to", args.out)
    api.dataset_download_files(DATASET, path=args.out, quiet=False, unzip=False)

    if args.keep_zip:
        print("done, zip kept at", os.path.join(args.out, "wikiart.zip"))
        return

    print("extracting")
    from kaggle.api.kaggle_api_extended import _extract_and_remove_zip
    _extract_and_remove_zip(os.path.join(args.out, "wikiart.zip"), args.out)
    print("done")


if __name__ == "__main__":
    main()
