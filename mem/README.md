# COMPASS Task-Judgment Memory (`mem/`)

This directory stores concise **task-judgment notes** and **reference field builders** that an agent consults when compiling a task skill into a layout-specific field specification (`compiled_field.json`) and runnable shell launch script (`run_<task>.sh`).

| Task | Judgment Notes | Reference Builder |
| --- | --- | --- |
| **Pack box** | [`pack_box.md`](pack_box.md) | [`pack_box_ref.py`](pack_box_ref.py) |
| **Pack earphone** | [`pack_earphone.md`](pack_earphone.md) | [`pack_earphone_ref.py`](pack_earphone_ref.py) |
| **Count fruit** | [`count_fruit.md`](count_fruit.md) | [`count_fruit_ref.py`](count_fruit_ref.py) |
| **Puzzle** | [`puzzle.md`](puzzle.md) | [`puzzle_ref.py`](puzzle_ref.py) |

Each reference builder takes calibrated 3D scene extents (`compass.perception.lift_mask_to_3d`) and returns a JSON-serializable stage schedule compliant with `compass.potential`, `compass.arbitration`, `compass.transitions`, and `python -m compass.replay --field-spec`.
