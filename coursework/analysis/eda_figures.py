"""Рисунки разведочного анализа базовых наборов (баланс классов, длины, сцены, освещение) → results/figures/eda_*.png."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from coursework.common import ROOT

OUT = ROOT / "results/figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def sms_figure():
    sms = pd.read_csv(ROOT / "manifests/sms/base.csv")
    sms["len"] = sms["text"].str.len()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    vc = sms["label"].value_counts()
    ax[0].bar(vc.index, vc.values, color=C[:2])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v} ({v / len(sms):.1%})".replace(".", ","), ha="center", va="bottom")
    ax[0].set(title="Баланс классов (SMS)", ylabel="сообщений")
    ax[0].set_ylim(0, vc.max() * 1.15)
    for lab, col in zip(["ham", "spam"], C):
        ax[1].hist(sms.loc[sms.label == lab, "len"].clip(upper=320), bins=40, alpha=0.65, color=col, label=lab, density=True)
    ax[1].set(title="Длина сообщения, символов (обрезано на 320)", ylabel="доля")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "eda_sms.png", dpi=200)
    plt.close(fig)
    return sms


def road_figure():
    bdd = pd.read_csv(ROOT / "manifests/road/base.csv")
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
    cls = bdd["classes"].fillna("").str.split("|").explode()
    cls = cls[cls != ""].value_counts()
    ax[0].barh(cls.index[::-1], cls.values[::-1], color=C[2])
    ax[0].set(title="Кадров с классом")
    for key, a, t, col in [("scene", ax[1], "Сцена", C[0]), ("lighting", ax[2], "Время суток", C[1])]:
        v = bdd[key].fillna("undefined").value_counts()
        a.barh(v.index[::-1], v.values[::-1], color=col)
        a.set(title=t)
    ax[3].hist(bdd["boxes"].clip(upper=60), bins=30, color=C[3])
    ax[3].set(title="Рамок на кадр (обрезано на 60)")
    fig.tight_layout()
    fig.savefig(OUT / "eda_road.png", dpi=200)
    plt.close(fig)
    return bdd


def main():
    sms = sms_figure()
    bdd = road_figure()
    print(len(sms), len(bdd))


if __name__ == "__main__":
    main()
