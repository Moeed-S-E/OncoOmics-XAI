import csv
import gzip
from pathlib import Path


def read_tsv_header(path: str | Path, *, compressed: bool = False) -> list[str]:
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as file:
        return next(csv.reader(file, delimiter="\t"))


def get_sample_ids(path: str | Path, *, compressed: bool = False) -> set[str]:
    header = read_tsv_header(path, compressed=compressed)
    if not header:
        return set()
    return set(header[1:])
