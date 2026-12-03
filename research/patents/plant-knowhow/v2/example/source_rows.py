"""Evaluate explicit preconditions on chronologically held-out Avedore cycles."""
import argparse
import csv
import json
import math
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

TASKS = {
    "tank1_aeration_end": ("BIOLOGY.LINE 3 TANK 1.PROCESSPHASE", 2, 1),
    "tank1_aeration_start": ("BIOLOGY.LINE 3 TANK 1.PROCESSPHASE", 1, 2),
    "tank2_aeration_end": ("BIOLOGY.LINE 3 TANK 2.PROCESSPHASE", 2, 1),
    "tank2_aeration_start": ("BIOLOGY.LINE 3 TANK 2.PROCESSPHASE", 1, 2),
    "inlet_1_to_2": ("BIOLOGY.LINE 3.PROCESSPHASE.INLET TANK", 1, 2),
    "inlet_2_to_1": ("BIOLOGY.LINE 3.PROCESSPHASE.INLET TANK", 2, 1),
    "outlet_1_to_2": ("BIOLOGY.LINE 3.PROCESSPHASE.OUTLET TANK", 1, 2),
    "outlet_2_to_1": ("BIOLOGY.LINE 3.PROCESSPHASE.OUTLET TANK", 2, 1),
}


def initial_condition(task, elapsed, do_margin, inlet_tank):
    if "_aeration_" in task:
        margin = do_margin[int(task[4]) - 1]
        return margin >= 0 if task.endswith("_end") else margin <= 0
    if task.startswith("inlet_"):
        return elapsed >= 40
    return inlet_tank == int(task[-1])


def load(path, include_event_timing=False, include_state_history=False):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        names = [name[:-6] for name in header if name.endswith(" value")]
        columns = [(header.index(name + " value"), header.index(name + " quality"))
                   for name in names]
        tag_indices = {name: names.index(name) for name, _, _ in TASKS.values()}
        do_pairs = [(names.index(f"BIOLOGY.LINE 3 TANK {tank}.O2"),
                     names.index(f"BIOLOGY.LINE 3 TANK {tank}.O2.SETPOINT")) for tank in (1, 2)]
        inlet_index = tag_indices[TASKS["inlet_1_to_2"][0]]
        histories = [deque(), deque()]
        history_tags = [i for i, name in enumerate(names)
                        if "PROCESSPHASE" in name or "PHASECODE" in name or ".SWM " in name]
        changes_by_tag = {}
        history_names = [f"{names[i]} {suffix}" for i in history_tags
                         for suffix in ("minutes since observed entry", "previous state")]
        tasks = {name: [] for name in TASKS}
        active = {name: None for name in TASKS}
        previous = {}
        latest = [(float("-inf"), math.nan)] * len(names)
        for raw in reader:
            observed = {i: float(raw[v]) for i, (v, q) in enumerate(columns)
                        if raw[v] and raw[q] == "0.0"}
            if not observed:
                continue
            minute = int(datetime.fromisoformat(raw[0]).timestamp() // 60)
            snapshot = tuple(value if 0 < minute - time <= 10 else math.nan
                             for time, value in latest)
            margins = tuple(snapshot[do] - snapshot[setpoint] for do, setpoint in do_pairs)
            changes = []
            for (do, _), history in zip(do_pairs, histories):
                while len(history) > 1 and history[1][0] <= minute - 10:
                    history.popleft()
                past = history[0][1] if history and 10 <= minute - history[0][0] <= 12 else math.nan
                changes.append(snapshot[do] - past)
            state_history = ()
            if include_state_history:
                extra = []
                for i in history_tags:
                    if i not in changes_by_tag or not math.isfinite(snapshot[i]):
                        extra.extend((math.nan, math.nan))
                        continue
                    entered, previous_state = changes_by_tag[i]
                    extra.extend((minute - entered if entered is not None else math.nan,
                                  previous_state))
                state_history = tuple(extra)
            for task, (tag, start_state, next_state) in TASKS.items():
                index = tag_indices[tag]
                if index not in observed:
                    continue
                state = observed[index]
                prior = previous.get(tag)
                adjacent = prior is not None and 0 < minute - prior[0] <= 2
                cycle = active[task] if adjacent else None
                if state == start_state and cycle is None and adjacent and prior[1] != state:
                    cycle = (minute, [])
                if cycle is not None:
                    start, points = cycle
                    elapsed = minute - start
                    if state != start_state:
                        tasks[task].extend(
                            (start, state == next_state and minute - time <= 10, features,
                             minute - time, state == next_state, ages)
                            if include_event_timing else
                            (start, state == next_state and minute - time <= 10, features)
                            for time, features, ages in points
                            if initial_condition(task, features[len(names)],
                                                 features[len(names)+1:len(names)+3],
                                                 features[inlet_index])
                        )
                        cycle = None
                    elif elapsed >= 20 and (not points or (points[-1][0] - start) // 10 < elapsed // 10):
                        ages = tuple(minute - time for time, _ in latest) if include_event_timing else None
                        points.append((minute, snapshot + (elapsed,) + margins + tuple(changes) + state_history, ages))
                active[task] = cycle
            for tag, index in tag_indices.items():
                if index in observed:
                    previous[tag] = minute, observed[index]
            for (do, _), history in zip(do_pairs, histories):
                if do in observed:
                    history.append((minute, observed[do]))
            if include_state_history:
                for i in history_tags:
                    if i not in observed:
                        continue
                    prev_time, prev_value = latest[i]
                    if minute - prev_time > 2:
                        changes_by_tag[i] = (None, math.nan)
                    elif observed[i] != prev_value:
                        changes_by_tag[i] = (minute, prev_value)
            for i, value in observed.items():
                latest[i] = minute, value
    return names + ["elapsed_minutes", "tank1_do_margin", "tank2_do_margin",
                    "tank1_do_change", "tank2_do_change"] + (history_names if include_state_history else []), tasks



