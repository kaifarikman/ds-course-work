"""Small side pilot: street scenes drawn from text prompts by Codex (built-in image generation) via the Codex SDK.

Not part of the coursework experiment: the images have no boxes and are not used for training.
No dataset frame or photo is sent to the service, only the prompts below.

Run with the selected local profile (CODEX_HOME comes from the launcher):
  ai-account run codex <profile> -- .cache/coursework/codex-venv/bin/python scripts/generate_images_codex.py
"""
import json
import time
from pathlib import Path

from openai_codex import Codex, Sandbox
from openai_codex.generated.v2_all import ReasoningEffort

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/codex_images"
MODEL, EFFORT = "gpt-6.1-terra", ReasoningEffort.medium  # agent model; pixels come from the image tool
STYLE = ("Photorealistic frame from a car dashcam, landscape 16:9, ordinary city street, eye level of a driver. "
         "Clearly visible: several passenger cars, a few pedestrians, traffic lights and road signs. No captions, "
         "no watermarks, no brand names.")
SCENES = {
    "day": "Clear sunny day, a signalised crossroads with a zebra crossing.",
    "night": "Late night, street lamps and headlights, wet asphalt reflections.",
    "rain": "Heavy rain, grey sky, drops on the windshield.",
    "snow": "Winter, falling snow, slush on the road.",
    "fog": "Dense morning fog, distant objects barely visible.",
    "dusk": "Low sun at dusk shining into the camera, long shadows.",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    with Codex() as codex:
        for name, scene in SCENES.items():
            target = OUT / f"{name}.png"
            if target.exists():
                continue
            thread = codex.thread_start(cwd=str(OUT), sandbox=Sandbox.workspace_write, model=MODEL)
            prompt = (f"Use your built-in image generation tool to create exactly one image, then save it as "
                      f"{target.name} in the current directory. Do not draw it with code.\n\n"
                      f"Image: {STYLE} {scene}")
            start = time.perf_counter()
            result = thread.run(prompt, effort=EFFORT)
            seconds = round(time.perf_counter() - start, 1)
            log.append(dict(name=name, model=MODEL, effort="medium", prompt=f"{STYLE} {scene}", seconds=seconds, saved=target.exists(),
                            answer=result.final_response))
            print(name, seconds, "s", "saved" if target.exists() else "NOT SAVED", "|", result.final_response, flush=True)
            if not target.exists():
                break  # do not spend quota on the remaining scenes if the first fails
    if log:
        path = OUT / "prompts.json"
        old = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(old + log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
