"""Запись искажённых копий 500 отложенных кадров BDD100K (метки не меняются)."""

import shutil

from PIL import Image, ImageEnhance, ImageFilter

from coursework.common import MANIFESTS, ROOT, protocol, read_csv

OUT = ROOT / "data/derived/robust"
TEST_FRAMES = 500


def conditions():
    """Искажения из протокола: имя условия → функция над изображением."""
    settings = protocol()["road"]["robustness"]
    result = {}
    for factor in settings["brightness"]:
        result[f"brightness_{factor:.2f}"] = lambda im, k=factor: ImageEnhance.Brightness(im).enhance(k)
    for sigma in settings["gaussian_sigma_px"]:
        result[f"blur_sigma{sigma}"] = lambda im, k=sigma: im.filter(ImageFilter.GaussianBlur(k))
    return result


def main():
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    test = [r for r in read_csv(MANIFESTS / "road/base.csv") if partitions[r["id"]] == "test"]
    if len(test) != TEST_FRAMES:
        raise ValueError(f"в тесте {len(test)} кадров, ожидалось {TEST_FRAMES}")
    distortions = conditions()
    for name, transform in distortions.items():
        for sub in ("images", "labels"):
            (OUT / name / sub).mkdir(parents=True, exist_ok=True)
        for r in test:
            with Image.open(ROOT / r["image"]) as im:
                transform(im.convert("RGB")).save(OUT / name / "images" / (r["id"] + ".jpg"), quality=95)
            shutil.copyfile(ROOT / r["label"], OUT / name / "labels" / (r["id"] + ".txt"))
    print("robustness sets", list(distortions))


if __name__ == "__main__":
    main()
