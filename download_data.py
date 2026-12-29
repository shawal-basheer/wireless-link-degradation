"""
Download the 11 original data files from the authors' repository into data_raw/.

Source:  https://github.com/wine-uoc/wisun_traces   (about 330 MB)
Run:     python download_data.py
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

# This exact version of the files was used for the results in this repository.
SOURCE = ("https://raw.githubusercontent.com/wine-uoc/wisun_traces/"
          "66c350d88d28fa39516fbc90722bdd3d9930d991")
NODES = ["5653", "55ad", "55e4", "5599", "55dd", "5565",
         "560b", "5632", "55b3", "5563", "630a"]
RAW = Path("data_raw")


def download(node):
    file = RAW / f"data_{node}.csv"
    if not file.exists():
        part = file.with_suffix(".part")        # a broken download never looks complete
        urlretrieve(f"{SOURCE}/{file.name}", part)
        part.replace(file)
    print(f"{file} ready", flush=True)


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, NODES))
