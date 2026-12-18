"""Сборка отчёта: delivery/latex/main.tex → delivery/latex/main.pdf (XeLaTeX).

Текст отчёта правится прямо в main.tex. Скрипт удаляет вспомогательные файлы прошлой сборки,
компилирует три раза (оглавление и ссылки), вписывает число страниц в реферат («Отчёт N с.»)
и сообщает о неразрешённых ссылках.
Запуск из корня проекта: .venv/bin/python -m delivery.build_pdf   (или python run.py report)
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / "delivery/latex"
TEX = LATEX / "main.tex"
PAGES = re.compile(r"Отчёт (\d+|XX) с\.")


def find_xelatex():
    for c in [shutil.which("xelatex"), *sorted(Path.home().glob("Library/TinyTeX/bin/*/xelatex")), "/Library/TeX/texbin/xelatex"]:
        if c and Path(c).exists():
            return str(c)
    raise SystemExit("xelatex не найден: установите TeX Live, MacTeX или TinyTeX")


def compile_once(xe):
    env = {**os.environ, "PATH": str(Path(xe).parent) + os.pathsep + os.environ["PATH"]}
    r = subprocess.run([xe, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                       cwd=LATEX, env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
        sys.exit(1)


def page_count():
    info = subprocess.run(["pdfinfo", str(LATEX / "main.pdf")], capture_output=True, text=True).stdout
    return int(re.search(r"Pages:\s+(\d+)", info).group(1))


def main():
    from delivery.prompt_registry import render

    render()
    xe = find_xelatex()
    for ext in ("aux", "toc", "out", "log"):
        (LATEX / f"main.{ext}").unlink(missing_ok=True)
    for _ in range(3):
        compile_once(xe)
    pages = page_count()
    text = TEX.read_text(encoding="utf-8")
    if PAGES.search(text) and PAGES.search(text).group(1) != str(pages):
        TEX.write_text(PAGES.sub(f"Отчёт {pages} с.", text, count=1), encoding="utf-8")
        compile_once(xe)
        pages = page_count()
    log = (LATEX / "main.log").read_text(errors="ignore")
    undefined = sorted(set(re.findall(r"Reference `([^']+)' on page \d+ undefined", log)))
    print(LATEX / "main.pdf", pages, "pages; undefined refs:", undefined or "none")
    if undefined or "There were undefined references" in log:
        raise SystemExit("Неразрешённые ссылки в отчёте")


if __name__ == "__main__":
    main()
