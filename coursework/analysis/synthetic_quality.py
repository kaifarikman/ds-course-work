"""Качество добавок относительно базовой обучающей выборки на выборках равного размера (seed 42).

sms:  перплексия GPT-2, статистики длины и словаря, критерии КС и Манна — Уитни, t-SNE по TF-IDF.
road: FID (с эталоном «база против базы»), яркость, объектов на кадр, размер рамки, t-SNE по признакам Inception.
Работает на CPU, чтобы не мешать замеру времени обучения.
"""

import argparse
import math
import random
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import linalg, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE

from coursework.common import CLASSES, MANIFESTS, RESULTS, ROOT, read_csv, save_json

FIG = RESULTS / "figures"
COLORS = {"base": "#4C72B0", "real": "#DD8452", "synthetic": "#55A868"}


def sample(rows, n, seed=42):
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


def describe(a, b):
    ks = stats.ks_2samp(a, b)
    mw = stats.mannwhitneyu(a, b)
    return dict(
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        median_a=float(np.median(a)),
        median_b=float(np.median(b)),
        ks_stat=float(ks.statistic),
        ks_p=float(ks.pvalue),
        mannwhitney_p=float(mw.pvalue),
    )


def perplexity(texts):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    nll, count, per_text = 0.0, 0, []
    with torch.no_grad():
        for t in texts:
            ids = tok(tok.bos_token + t, return_tensors="pt", truncation=True, max_length=256).input_ids
            loss = model(ids, labels=ids).loss.item()
            n = ids.shape[1] - 1
            nll += loss * n
            count += n
            per_text.append(math.exp(loss))
    return math.exp(nll / count), per_text


def sms():
    import html

    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "sms/splits.csv")}
    base = [r for r in read_csv(MANIFESTS / "sms/base.csv") if partitions[r["id"]] != "test"]
    real = read_csv(MANIFESTS / "sms/real.csv")
    synthetic = read_csv(MANIFESTS / "sms/synthetic_final.csv")
    n = 1000
    groups = {"base": sample(base, n), "real": real, "synthetic": sample(synthetic, n)}
    groups.update(
        {
            f"synthetic:{m}": sample([r for r in synthetic if r["method"] == m], n)
            for m in sorted({r["method"] for r in synthetic})
        }
    )
    out, per = {}, {}
    base_vocab = Counter(w for r in base for w in html.unescape(r["text"]).lower().split())
    for name, rows in groups.items():
        texts = [html.unescape(r["text"]) for r in rows]
        ppl, per_text = perplexity(texts)
        words = [w for t in texts for w in t.lower().split()]
        out[name] = dict(
            n=len(rows),
            spam_share=sum(r["label"] == "spam" for r in rows) / len(rows),
            perplexity_gpt2=ppl,
            median_text_perplexity=float(np.median(per_text)),
            mean_chars=float(np.mean([len(t) for t in texts])),
            mean_words=float(np.mean([len(t.split()) for t in texts])),
            type_token_ratio=len(set(words)) / len(words),
            share_words_unseen_in_base=sum(base_vocab[w] == 0 for w in words) / len(words),
        )
        per[name] = dict(chars=[len(t) for t in texts], ppl=per_text)
    tests = {
        f"base_vs_{k}": dict(
            chars=describe(per["base"]["chars"], per[k]["chars"]), text_perplexity=describe(per["base"]["ppl"], per[k]["ppl"])
        )
        for k in per
        if k != "base"
    }
    # t-SNE по символьному TF-IDF: занимает ли синтетика ту же область, что и база?
    rows = groups["base"] + groups["real"] + groups["synthetic"]
    tags = ["base"] * len(groups["base"]) + ["real"] * len(groups["real"]) + ["synthetic"] * len(groups["synthetic"])
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform([r["text"] for r in rows])
    Y = TSNE(2, init="random", random_state=42, perplexity=30).fit_transform(X.toarray())
    plot_tsne(Y, tags, [r["label"] for r in rows], "sms_tsne.png", "SMS: t-SNE of character TF-IDF")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for k in ("base", "real", "synthetic"):
        ax[0].hist(np.clip(per[k]["chars"], 0, 400), bins=40, alpha=0.5, density=True, label=k, color=COLORS[k])
        ax[1].hist(np.log10(per[k]["ppl"]), bins=40, alpha=0.5, density=True, label=k, color=COLORS[k])
    ax[0].set_xlabel("characters per message")
    ax[1].set_xlabel("log10 GPT-2 perplexity per message")
    for a in ax:
        a.legend()
        a.set_ylabel("density")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "sms_distributions.png", dpi=150)
    save_json(
        RESULTS / "sms_synthetic_quality.json",
        dict(
            samples=out,
            tests=tests,
            note="equal samples of 1000 (real: all 167); GPT-2 small, corpus perplexity = exp(mean token NLL)",
        ),
    )
    print(out)


def plot_tsne(Y, tags, labels, name, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for k in ("base", "synthetic", "real"):
        idx = [i for i, t in enumerate(tags) if t == k]
        ax.scatter(Y[idx, 0], Y[idx, 1], s=6 if k != "real" else 14, alpha=0.6, label=k, color=COLORS[k])
    ax.set_title(title)
    ax.legend()
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def inception_features(paths):
    import hashlib

    key = hashlib.sha256("\n".join(map(str, paths)).encode()).hexdigest()[:16]
    cache = ROOT / f".cache/coursework/inception_{key}.npy"
    if cache.exists():
        return np.load(cache)
    out = _inception_features(paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def _inception_features(paths):
    from pytorch_fid.inception import InceptionV3

    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            batch = []
            for p in paths[i : i + 32]:
                with Image.open(p) as im:
                    batch.append(np.asarray(im.convert("RGB").resize((299, 299), Image.BILINEAR), dtype=np.float32) / 255)
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
            feats.append(model(x)[0].squeeze(-1).squeeze(-1).numpy())
    return np.concatenate(feats)


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)  # SciPy >= 1.16 dropped the disp argument
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))


def frame_stats(rows):
    bright, objects, areas = [], [], {k: [] for k in CLASSES}
    for r in rows:
        with Image.open(ROOT / r["image"]) as im:
            bright.append(float(np.asarray(im.convert("L").resize((160, 90))).mean()))
        lines = (ROOT / r["label"]).read_text().split("\n")
        boxes = [l.split() for l in lines if l.strip()]
        objects.append(len(boxes))
        for b in boxes:
            areas[CLASSES[int(b[0])]].append(float(b[3]) * float(b[4]))
    return bright, objects, areas


def road():
    partitions = {r["id"]: r["partition"] for r in read_csv(MANIFESTS / "road/splits.csv")}
    dev = [r for r in read_csv(MANIFESTS / "road/base.csv") if partitions[r["id"]] != "test"]
    real = read_csv(MANIFESTS / "road/real.csv")
    synthetic = read_csv(MANIFESTS / "road/synthetic_final.csv")
    n = 1000
    shuffled = sample(dev, 2 * n)
    base_a, base_b = shuffled[:n], shuffled[n:]
    synth = sample(synthetic, n)
    feats = {
        k: inception_features([ROOT / r["image"] for r in rows])
        for k, rows in (("base_a", base_a), ("base_b", base_b), ("synthetic", synth), ("real", real))
    }
    result = dict(
        fid_base_vs_base=fid(feats["base_a"], feats["base_b"]),
        fid_base_vs_synthetic=fid(feats["base_a"], feats["synthetic"]),
        fid_base_vs_real=fid(feats["base_a"][: len(real)], feats["real"]),
        fid_base_vs_base_at_real_size=fid(feats["base_a"][: len(real)], feats["base_b"][: len(real)]),
        samples=dict(base=n, synthetic=n, real=len(real)),
        note="pytorch-fid InceptionV3 pool3, 299x299 bilinear, CPU. FID at n=79 is strongly biased upward; "
        "compare it with the base-vs-base value at the same size.",
    )
    stats_by = {k: frame_stats(rows) for k, rows in (("base", base_a), ("synthetic", synth), ("real", real))}
    result["brightness"] = {k: describe(stats_by["base"][0], v[0]) for k, v in stats_by.items() if k != "base"}
    result["objects_per_frame"] = {k: describe(stats_by["base"][1], v[1]) for k, v in stats_by.items() if k != "base"}
    result["box_area_share_median"] = {
        k: {c: float(np.median(a)) if a else None for c, a in v[2].items()} for k, v in stats_by.items()
    }
    result["boxes_per_class"] = {k: {c: len(a) for c, a in v[2].items()} for k, v in stats_by.items()}
    Y = TSNE(2, init="random", random_state=42, perplexity=30).fit_transform(
        np.concatenate([feats["base_a"], feats["synthetic"], feats["real"]])
    )
    tags = ["base"] * n + ["synthetic"] * n + ["real"] * len(real)
    plot_tsne(Y, tags, None, "road_tsne.png", "Frames: t-SNE of Inception features")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for k in ("base", "real", "synthetic"):
        ax[0].hist(stats_by[k][0], bins=30, alpha=0.5, density=True, label=k, color=COLORS[k])
        ax[1].hist(np.clip(stats_by[k][1], 0, 60), bins=30, alpha=0.5, density=True, label=k, color=COLORS[k])
    ax[0].set_xlabel("mean luminance (0-255)")
    ax[1].set_xlabel("objects per frame")
    for a in ax:
        a.legend()
        a.set_ylabel("density")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "road_distributions.png", dpi=150)
    save_json(RESULTS / "road_synthetic_quality.json", result)
    print({k: v for k, v in result.items() if k.startswith("fid")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["sms", "road"])
    torch.set_num_threads(2)
    {"sms": sms, "road": road}[parser.parse_args().task]()
