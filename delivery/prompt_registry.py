"""Export exact prompt strings and render the report appendices from the protocol registry."""
import argparse
import ast
import sqlite3
from pathlib import Path
from unittest.mock import patch

from coursework.annotation import qwen_check_photos as photos
from coursework.annotation import qwen_check_sms as sms
from coursework.synthesis import generate_sms_llm as paraphrase

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "docs/prompts"
PROTOCOL = ROOT / "delivery/ai-protocol.md"
LATEX = ROOT / "delivery/latex"


def codex_constants():
    # The Codex SDK lives in a separate environment. Read its literal assignments
    # without importing the SDK or initiating a connection.
    source = ROOT / "coursework/experiments/edit_frames_codex.py"
    tree = ast.parse(source.read_text())
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("PROMPT_VERSION", "PROMPT", "LOOKS")
    }


def block(title, text):
    return f"## {title}\n\n```text\n{text}\n```\n"


def extracted():
    codex = codex_constants()
    with patch.dict(photos.RULES, {"{name}": "{rule}"}):
        template = photos.class_prompt("{name}")
    return {
        "sms-paraphrase-v1.md": (
            "# SMS paraphrase\n\n"
            f"Версия: {paraphrase.PROMPT_VERSION}. Модель: {paraphrase.MODEL}, Ollama. "
            f"temperature={paraphrase.TEMPERATURE}, seed=seed_for(parent_id) "
            "(первые 8 hex-символов SHA-256 от parent_id + PROMPT_VERSION), num_predict=400, "
            "think=False, format=json. Пользовательское сообщение — исходный текст SMS без изменений.\n\n"
            + block("SYSTEM", paraphrase.SYSTEM)
        ),
        "qwen-check-sms.md": (
            "# Независимая разметка SMS\n\n"
            f"Модель: {sms.MODEL}, Ollama. temperature=0, seed=42, think=False, format=json. "
            "Пользовательское сообщение — замаскированный текст задания; ручные метки скрыты.\n\n"
            + block("SYSTEM (включая CODEBOOK)", sms.SYSTEM)
        ),
        "qwen-check-photos.md": (
            "# Независимая разметка кадров\n\n"
            f"Модель: {photos.MODEL}, Ollama. temperature=0, seed=42, num_predict=1500, timeout=900 с. "
            "Один пользовательский запрос с JPEG на класс; ручные рамки скрыты.\n\n"
            + block("Шаблон class_prompt(name)", template)
            + "\n".join(block(name, photos.class_prompt(name)) for name in photos.CLASSES)
        ),
        "codex-restyle-hq-v2.md": (
            "# Редактирование кадров Codex\n\n"
            f"Версия: {codex['PROMPT_VERSION']}. Модель: gpt-6.1-terra, effort=medium, "
            "seed и temperature для модели не заданы. Seed отбора родителей=42. "
            "Вход: текст PROMPT.format(name=name, look=LOOKS[look]) и LocalImageInput.\n\n"
            + block("PROMPT", codex["PROMPT"])
            + "\n".join(block(f"LOOKS[{name}]", value) for name, value in codex["LOOKS"].items())
        ),
    }


def registry_rows():
    section = PROTOCOL.read_text().split("## Реестр этапов с ИИ\n", 1)[1].split("\n## ", 1)[0]
    rows = [line.strip().strip("|").split("|") for line in section.splitlines() if line.startswith("|")]
    header = [cell.strip() for cell in rows[0]]
    records = [[cell.strip() for cell in row] for row in rows[2:]]
    if any(len(row) != len(header) or not all(row) for row in records):
        raise ValueError("В реестре есть пустые или лишние ячейки")
    return header, records


def verify():
    for name, expected in extracted().items():
        if (PROMPTS / name).read_bytes() != expected.encode("utf-8"):
            raise ValueError(f"{name}: экспорт не совпадает с кодом; python -m delivery.prompt_registry --export")
    header, records = registry_rows()
    registry = "\n".join(" ".join(row) for row in records)
    for path in (ROOT / "coursework").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PROMPT_VERSION":
                    if ast.literal_eval(node.value) not in registry:
                        raise ValueError(f"{path}: PROMPT_VERSION отсутствует в реестре")
                if isinstance(target, ast.Name) and target.id == "PROMPT":
                    source = str(path.relative_to(ROOT))
                    if source not in registry:
                        raise ValueError(f"{source}: PROMPT отсутствует в реестре")
    for path in PROMPTS.glob("*.md"):
        if path.name not in registry:
            raise ValueError(f"{path.name}: отсутствует в реестре")
    cache = ROOT / ".cache/coursework/sms_llm.sqlite"
    if cache.exists():
        with sqlite3.connect(f"file:{cache}?mode=ro", uri=True) as db:
            n, low, high = db.execute("select count(*), min(temperature), max(temperature) from paraphrase").fetchone()
        if f"{n} записей; temperature {low}–{high}" not in registry:
            raise ValueError("Статистика кеша SMS расходится с реестром")
    return header, records


ESCAPE = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "<": r"\textless{}", ">": r"\textgreater{}",
}


def tex(text):
    # Allow wrapping at path punctuation and preserve the rendered text.
    return "".join(ESCAPE.get(c, c) + (r"\allowbreak{}" if c in "/_.-" else "") for c in text)


def render():
    header, records = verify()
    widths = ("0.13", "0.18", "0.19", "0.22", "0.28")
    columns = "".join(r">{\raggedright\arraybackslash}p{(\linewidth - 8\tabcolsep)*\real{" + w + "}}" for w in widths)
    table = [r"\begin{longtable}{@{}" + columns + "@{}}",
             r"\caption{Реестр этапов использования ИИ}\label{tab:ai_registry}\\",
             r"\toprule", " & ".join(map(tex, header)) + r"\\", r"\midrule",
             r"\endfirsthead", r"\toprule", " & ".join(map(tex, header)) + r"\\",
             r"\midrule", r"\endhead", r"\bottomrule", r"\endlastfoot"]
    table.extend(" & ".join(tex(cell.replace("`", "")) for cell in row) + r"\\ \midrule" for row in records)
    table.append(r"\end{longtable}")
    (LATEX / "ai_registry.tex").write_text("\n".join(table) + "\n")
    appendix = []
    for path in sorted(PROMPTS.glob("*.md")):
        appendix.append(r"\subsection*{" + tex(path.name) + "}")
        appendix.append(r"\begingroup\small\singlespacing\raggedright\ttfamily\setlength{\parindent}{0pt}")
        for line in path.read_text().splitlines():
            appendix.append(tex(line) + r"\par" if line else r"\vspace{.5\baselineskip}")
        appendix.append(r"\endgroup")
    (LATEX / "ai_prompts.tex").write_text("\n".join(appendix) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Обновить файлы промптов из кода")
    args = parser.parse_args()
    if args.export:
        for name, text in extracted().items():
            (PROMPTS / name).write_text(text)
    render()


if __name__ == "__main__":
    main()
