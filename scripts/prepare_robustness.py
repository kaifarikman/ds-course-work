"""Write the distorted copies of the 500 held-out BDD100K frames (labels unchanged)."""
import shutil

from PIL import Image, ImageEnhance, ImageFilter

from common import MANIFESTS, ROOT, read_csv

OUT = ROOT / "data/derived/robust"
CONDITIONS = {
    "brightness_0.75": lambda im: ImageEnhance.Brightness(im).enhance(0.75),
    "brightness_0.50": lambda im: ImageEnhance.Brightness(im).enhance(0.50),
    "blur_sigma1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
    "blur_sigma2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
}


def main():
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    test = [r for r in read_csv(MANIFESTS / "road/base.csv") if partitions[r["id"]] == "test"]
    assert len(test) == 500
    for name, transform in CONDITIONS.items():
        for sub in ("images", "labels"):
            (OUT / name / sub).mkdir(parents=True, exist_ok=True)
        for r in test:
            with Image.open(ROOT / r["image"]) as im:
                transform(im.convert("RGB")).save(OUT / name / "images" / (r["id"] + ".jpg"), quality=95)
            shutil.copyfile(ROOT / r["label"], OUT / name / "labels" / (r["id"] + ".txt"))
    print("robustness sets", list(CONDITIONS))


if __name__ == "__main__":
    main()
