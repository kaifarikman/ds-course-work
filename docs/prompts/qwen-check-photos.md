# Независимая разметка кадров

Модель: qwen2.5vl:7b, Ollama. temperature=0, seed=42, num_predict=1500, timeout=900 с. Один пользовательский запрос с JPEG на класс; ручные рамки скрыты.

## Шаблон class_prompt(name)

```text
Detect every instance of one object class in this street photo, including small and distant ones.
Class definition - {name}: {rule}
Answer with JSON only: [{"label": "{name}", "bbox_2d": [x1, y1, x2, y2]}, ...] in pixel coordinates; [] if none.
```
## car

```text
Detect every instance of one object class in this street photo, including small and distant ones.
Class definition - car: passenger cars, SUVs, minivans (parked too). Not buses, trucks, vans for cargo, motorcycles, bicycles.
Answer with JSON only: [{"label": "car", "bbox_2d": [x1, y1, x2, y2]}, ...] in pixel coordinates; [] if none.
```

## person

```text
Detect every instance of one object class in this street photo, including small and distant ones.
Class definition - person: a pedestrian on foot. Not drivers, not cyclists or motorcyclists riding, not people inside vehicles, not pictures of people.
Answer with JSON only: [{"label": "person", "bbox_2d": [x1, y1, x2, y2]}, ...] in pixel coordinates; [] if none.
```

## traffic light

```text
Detect every instance of one object class in this street photo, including small and distant ones.
Class definition - traffic light: one road or pedestrian signal housing, any side. Not the pole, not countdown timers.
Answer with JSON only: [{"label": "traffic light", "bbox_2d": [x1, y1, x2, y2]}, ...] in pixel coordinates; [] if none.
```

## traffic sign

```text
Detect every instance of one object class in this street photo, including small and distant ones.
Class definition - traffic sign: the face of a road sign (regulatory, warning, direction, parking). Not the back side, not street-name plates, shop signs or advertising.
Answer with JSON only: [{"label": "traffic sign", "bbox_2d": [x1, y1, x2, y2]}, ...] in pixel coordinates; [] if none.
```
