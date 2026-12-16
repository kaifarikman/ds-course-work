"""Загрузка официального релиза BDD100K и выбранных JPEG из архива с проверкой CRC."""

import concurrent.futures
import hashlib
import struct
import threading
import time
import zipfile
import zlib
from functools import cached_property

import requests

from coursework.common import CACHE

SERVER = "http://128.32.162.150/bdd100k"
STORE = CACHE / "bdd"
LABELS = "bdd100k_labels.zip"
IMAGES = "bdd100k_images_100k.zip"
LABEL_BYTES = 189638612
_sessions = threading.local()


def byte_range(name, start, end):
    if not hasattr(_sessions, "http"):
        _sessions.http = requests.Session()
    for attempt in range(5):
        try:
            r = _sessions.http.get(f"{SERVER}/{name}", headers={"Range": f"bytes={start}-{end}"}, timeout=(10, 12))
            r.raise_for_status()
            content_range = r.headers["Content-Range"]
            first, total = content_range.removeprefix("bytes ").split("/")
            if r.status_code != 206 or first != f"{start}-{end}" or len(r.content) != end - start + 1:
                raise ValueError(f"Incorrect range: {content_range}")
            return r.content, int(total)
        except (requests.RequestException, ValueError, KeyError):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def labels_archive():
    STORE.mkdir(parents=True, exist_ok=True)
    target = STORE / "labels-100k.zip"
    if not target.exists():
        _, total = byte_range(LABELS, 0, 0)
        step = 512 * 1024

        def chunk(start):
            return byte_range(LABELS, start, min(start + step, total) - 1)[0]

        temp = target.with_suffix(".partial")
        with concurrent.futures.ThreadPoolExecutor(12) as pool, temp.open("wb") as stream:
            for data in pool.map(chunk, range(0, total, step)):
                stream.write(data)
        with zipfile.ZipFile(temp) as archive:
            if temp.stat().st_size != LABEL_BYTES or archive.testzip() is not None:
                raise ValueError("Incomplete BDD label archive")
            for split in ("train", "val"):
                if not any(n.startswith(f"100k/{split}/") and n.endswith(".json") for n in archive.namelist()):
                    raise ValueError(f"Missing annotation split: {split}")
        temp.replace(target)
    with target.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != "7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a"
        ):
            raise ValueError("Unexpected revision of the per-image labels")
    return target


class ImageStore:
    """Read central directory once, then request one bounded range per JPEG."""

    @cached_property
    def members(self):
        # разреженный файл показывает zipfile настоящие смещения ZIP64 без загрузки изображений
        index = STORE / "images.directory"
        if not index.exists():
            _, length = byte_range(IMAGES, 0, 0)
            tail_size = 24 * 1024 * 1024
            start = length - tail_size
            step = 512 * 1024

            def chunk(offset):
                return byte_range(IMAGES, offset, min(length, offset + step) - 1)[0]

            tmp = index.with_suffix(".partial-index")
            with tmp.open("wb") as stream, concurrent.futures.ThreadPoolExecutor(12) as pool:
                stream.seek(start)
                for data in pool.map(chunk, range(start, length, step)):
                    stream.write(data)
            with zipfile.ZipFile(tmp) as archive:
                if len(archive.infolist()) < 99000:
                    raise ValueError("Incomplete BDD image ZIP directory")
            tmp.replace(index)
        with zipfile.ZipFile(index) as archive:
            return {i.filename: i for i in archive.infolist() if i.filename.endswith(".jpg")}

    def fetch(self, split, name, target):
        info = self.members[f"100k/{split}/{name}"]
        if target.exists() and zlib.crc32(target.read_bytes()) == info.CRC:
            return
        start = info.header_offset
        buf, _ = byte_range(IMAGES, start, start + info.compress_size + 512)
        if buf[:4] != b"PK\x03\x04":
            raise ValueError(name)
        n, extra = struct.unpack_from("<HH", buf, 26)
        offset = 30 + n + extra
        data = buf[offset : offset + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, wbits=-15)
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError(f"JPEG CRC mismatch: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        labels = pool.submit(labels_archive)
        images = pool.submit(lambda: len(ImageStore().members))
        with zipfile.ZipFile(labels.result()) as z:
            print("Labels:", z.namelist()[:12], flush=True)
        print("Images indexed:", images.result())
