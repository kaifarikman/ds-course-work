# Редактирование кадров Codex

Версия: restyle-hq-v2. Модель: gpt-6.1-terra, effort=medium, seed и temperature для модели не заданы. Seed отбора родителей=42. Вход: текст PROMPT.format(name=name, look=LOOKS[look]) и LocalImageInput.

## PROMPT

```text
Edit the attached dashcam photo with your built-in image generation tool and save the single result as {name} in the current directory. Do not draw with code.

Change the weather and lighting to {look}. Also make it a high-quality photograph: sharp focus, no motion blur, no sensor noise or compression artefacts, clean detail and natural colours, as if shot on a good camera. Sharpen what is already there; never invent detail that changes what an object is.
This image keeps its existing object annotations, so: every car, person, traffic light and traffic sign must stay at exactly the same pixel position, size and shape; do not add, remove, move, resize or replace any object; keep the same camera viewpoint, crop and 16:9 framing, including very small distant objects.
```
## LOOKS[night]

```text
night: dark sky, street lamps and headlights on
```

## LOOKS[rain]

```text
heavy rain: grey sky, wet road with reflections
```

## LOOKS[fog]

```text
light fog: reduced contrast in the distance
```

## LOOKS[snow]

```text
winter: snow on roadsides and roofs, overcast sky
```

## LOOKS[dusk]

```text
dusk: low warm sun and long shadows
```
