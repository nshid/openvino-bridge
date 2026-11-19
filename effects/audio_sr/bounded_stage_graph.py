"""Bounded AudioSR stage graph for isolated scheduling trials.

The GPU lane is serialized so two neural models never compete for VRAM.
The CPU lane may prepare only the next group while the current group runs.
The caller owns checkpoint validation and stage subprocess supervision.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable, Sequence


STAGES = ("prepare", "condition", "diffuse", "vae", "mel", "vocoder", "finish")
CPU_STAGES = frozenset(("prepare", "mel", "finish"))


@dataclass(frozen=True)
class Node:
    group: int
    stage: str
    dependencies: tuple[tuple[int, str], ...]
    resource: str

    @property
    def key(self) -> tuple[int, str]:
        return self.group, self.stage


def plan(group_count: int) -> tuple[Node, ...]:
    if group_count < 1:
        raise ValueError("At least one group is required")
    nodes = []
    for group in range(group_count):
        for offset, stage in enumerate(STAGES):
            deps = []
            if offset:
                deps.append((group, STAGES[offset - 1]))
            if group and stage == "prepare":
                # Start a single group ahead, after the prior conditioner.
                deps.append((group - 1, "condition"))
            if group and stage == "condition":
                # Finish all previous GPU work before loading another group.
                deps.append((group - 1, "finish"))
            nodes.append(Node(group, stage, tuple(deps),
                              "cpu" if stage in CPU_STAGES else "gpu"))
    return tuple(nodes)


def execute(nodes: Sequence[Node], run_stage: Callable[[int, str], None],
            on_event: Callable[[str, Node], None] | None = None) -> None:
    """Walk a DAG with one CPU worker and one GPU worker; stop on failure."""
    keys = {node.key for node in nodes}
    if len(keys) != len(nodes) or any(dep not in keys for node in nodes for dep in node.dependencies):
        raise ValueError("Graph has duplicate nodes or missing dependencies")
    completed: set[tuple[int, str]] = set()
    submitted: set[tuple[int, str]] = set()
    running: dict[Future, Node] = {}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="audiosr-cpu") as cpu, \
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="audiosr-gpu") as gpu:
        while len(completed) < len(nodes):
            occupied = {node.resource for node in running.values()}
            for node in nodes:
                if (node.key in submitted or node.resource in occupied or
                        not all(dep in completed for dep in node.dependencies)):
                    continue
                if on_event:
                    on_event("start", node)
                executor = cpu if node.resource == "cpu" else gpu
                running[executor.submit(run_stage, node.group, node.stage)] = node
                submitted.add(node.key)
                occupied.add(node.resource)
            if not running:
                raise ValueError("Stage graph has a cycle")
            done, _ = wait(tuple(running), return_when=FIRST_COMPLETED)
            for future in done:
                node = running.pop(future)
                try:
                    future.result()
                except BaseException:
                    for pending in running:
                        pending.cancel()
                    raise
                completed.add(node.key)
                if on_event:
                    on_event("complete", node)
