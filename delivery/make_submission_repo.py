"""Копирование кода, конфигурации, сводных результатов и отчёта в чистый репозиторий без данных.

Запуск: python delivery/make_submission_repo.py [каталог]   (по умолчанию ../ds-course-work-submission)
Данные поставляются отдельно: delivery/sms.zip и delivery/road.zip.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "ds-course-work-submission"

FILES = {
    "README.md": "README.md",
    "run.py": "run.py",
    "delivery/latex/main.pdf": "report.pdf",
    "delivery/report.md": "delivery/report.md",
    "delivery/latex/template.tex": "delivery/latex/template.tex",
    "delivery/SHA256SUMS": "data/SHA256SUMS",
    "requirements.lock": "requirements.lock",
    "pyproject.toml": "pyproject.toml",
    "LICENSE": "LICENSE",
    "configs/protocol.yaml": "configs/protocol.yaml",
    "docs/annotation-codebook.md": "docs/annotation-codebook.md",
    "docs/datasets.md": "docs/datasets.md",
    "docs/annotation-summary.md": "docs/annotation-summary.md",
    "docs/prompts/annotation-agent-prompt.md": "docs/prompts/annotation-agent-prompt.md",
    "docs/prompts/coursework-planning-prompt.md": "docs/prompts/coursework-planning-prompt.md",
    "delivery/ai-protocol.md": "delivery/ai-protocol.md",
}
TREES = {"coursework": "**/*.py", "delivery": "*.py", "delivery/report/screenshots": "*.png", "results/figures": "*.png"}
RESULT_FILES = ["*.csv", "*.json"]
COLLECTOR = ["pyproject.toml", "README.md", "sources.yaml", "src", "tests"]
GITIGNORE = "__pycache__/\n.venv/\n.cache/\ndata/\n!data/SHA256SUMS\nruns/\nmanifests/\n.DS_Store\n"


def main():
    if TARGET.exists():
        if not (TARGET / ".git").exists():
            raise SystemExit(f"{TARGET} exists and is not a submission repo; refusing to overwrite")
        for p in TARGET.iterdir():
            if p.name != ".git":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    TARGET.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src, dst in FILES.items():
        if (ROOT / src).exists():
            (TARGET / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / src, TARGET / dst)
            copied += 1
        else:
            print("missing", src)
    for tree, pattern in TREES.items():
        for p in (ROOT / tree).glob(pattern):
            target = TARGET / tree / p.relative_to(ROOT / tree)  # подпакеты сохраняются
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            copied += 1
    (TARGET / "results").mkdir(exist_ok=True)
    for pattern in RESULT_FILES:
        for p in (ROOT / "results").glob(pattern):
            shutil.copy2(p, TARGET / "results" / p.name)
            copied += 1
    for name in COLLECTOR:
        src = ROOT / "sms_collector" / name
        dst = TARGET / "sms_collector" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", ".DS_Store"))
        else:
            shutil.copy2(src, dst)
    (TARGET / ".gitignore").write_text(GITIGNORE)
    if not (TARGET / ".git").exists():
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=TARGET, check=True)
    print(TARGET, copied, "files copied")


if __name__ == "__main__":
    main()
