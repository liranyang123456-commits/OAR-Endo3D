import io, os, zipfile, hashlib, requests, time, argparse, re, zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from struct import unpack

BASE = (
    "https://zenodo.org/api/records/17598453/files/DRENDS_ExVivo_Sequences.zip/content"
)
ROOT = Path(".local/data/drends")
SIZE = 3805507338


def fetch(start, end):
    for attempt in range(5):
        try:
            r = requests.get(
                BASE + f"?part={start}-{end}",
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(12, 60),
            )
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"
            ):
                raise IOError(
                    f"Bad HTTP range: {r.status_code}, {r.headers.get('Content-Range')}"
                )
            if len(r.content) != end - start + 1:
                raise IOError("Incomplete range")
            return r.content
        except (OSError, requests.RequestException):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


class ZipIndex(io.BytesIO):
    def __init__(self):
        self.start = SIZE - 131072
        super().__init__(fetch(self.start, SIZE - 1))

    def seek(self, n, whence=0):
        return super().seek(n - self.start if whence == 0 else n, whence) + self.start

    def tell(self):
        return super().tell() + self.start


def download(info):
    file = ROOT / info.filename
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists() and file.stat().st_size == info.file_size:
        return
    h = fetch(info.header_offset, info.header_offset + 29)
    a, b = unpack("<HH", h[-4:])
    start = info.header_offset + 30 + a + b
    end = start + info.compress_size
    parts = range(start, end, 4 * 1024 * 1024)

    def part(p):
        return fetch(p, min(end, p + 4 * 1024 * 1024) - 1)

    decompress = zlib.decompressobj(-15) if info.compress_type == 8 else None
    if info.compress_type not in (0, 8):
        raise ValueError(info.compress_type)
    crc = 0
    tmp = file.with_suffix(".partial")
    with tmp.open("wb") as dst, ThreadPoolExecutor(max_workers=4) as pool:
        for blob in pool.map(part, parts):
            data = decompress.decompress(blob) if decompress else blob
            dst.write(data)
            crc = zlib.crc32(data, crc)
        if decompress:
            data = decompress.flush()
            dst.write(data)
            crc = zlib.crc32(data, crc)
    if tmp.stat().st_size != info.file_size or crc != info.CRC:
        raise IOError(info.filename)
    os.replace(tmp, file)
    print(info.filename, info.file_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--stereo", action="store_true", help="Include right-camera video for the four tissue sequences")
    args = p.parse_args()
    if args.download:
        response = requests.get(
            BASE.replace("DRENDS_ExVivo_Sequences.zip", "DRENDS.zip"), timeout=60
        )
        response.raise_for_status()
        if (
            hashlib.md5(response.content).hexdigest()
            != "f8b6e9472e71c1c6191787f8a8261d95"
        ):
            raise IOError("Calibration archive checksum mismatch")
        ROOT.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(response.content)) as meta:
            for name in (
                "calibration.json",
                "fine_transform.json",
                "workspace_mask.png",
            ):
                (ROOT / name).write_bytes(meta.read("DRENDS/ExVivo/" + name))
    with zipfile.ZipFile(ZipIndex()) as z:
        data = z.infolist()
        print([(i.filename, i.file_size) for i in data[:14]], flush=True)
        if args.download:
            for i in data:
                if re.fullmatch(
                    r"(Seq\d+_(Colon|Stomach|Pancreas|Intestine)_Med|Seq_Pattern)/(left\.mp4|timestamps\.csv|point_clouds\.hdf5)",
                    i.filename,
                    re.I,
                ):
                    download(i)
                elif args.stereo and re.fullmatch(r"Seq\d+_(Colon|Stomach|Pancreas|Intestine)_Med/right\.mp4",i.filename):
                    download(i)
