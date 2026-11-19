"""Checkpoint-aware task graph for experimental AudioSR worker services.

Tasks are admitted only after dependencies validate and resource reservations
fit. A GPU action may call a persistent external worker; this scheduler does
not copy or share model objects between Python processes. Not yet wired into
the Audacity effect.
"""

from __future__ import annotations
import experiment_paths

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Callable


@dataclass(frozen=True)
class Task:
    name: str
    requires: tuple[str, ...]
    resource: str  # "cpu", "gpu", or "io"
    action: Callable[[], None]
    checkpoint: Path
    validate: Callable[[Path], bool]
    reserve_ram_gib: float = 0.0
    priority: int = 0
    cpu_fallback: Callable[[], None] | None = None


@dataclass
class Event:
    task: str
    state: str
    resource: str
    elapsed_seconds: float = 0.0
    detail: str = ""


@dataclass
class DependencyQueue:
    tasks: list[Task]
    available_ram_gib: Callable[[], float]
    ram_floor_gib: float = 3.5
    available_commit_gib: Callable[[], float] | None = None
    commit_floor_gib: float = 4.0
    allow_paging: bool = False
    cancelled: threading.Event = field(default_factory=threading.Event)
    report: Callable[[Event], None] = lambda _event: None

    def _check_graph(self) -> dict[str, Task]:
        nodes = {task.name: task for task in self.tasks}
        if len(nodes) != len(self.tasks):
            raise ValueError("Duplicate AudioSR task name")
        for task in self.tasks:
            if task.resource not in ("cpu", "gpu", "io"):
                raise ValueError(f"Unknown resource for {task.name}: {task.resource}")
            if task.reserve_ram_gib < 0 or task.name in task.requires:
                raise ValueError(f"Invalid reservation or self-dependency: {task.name}")
            if any(required not in nodes for required in task.requires):
                raise ValueError(f"Missing dependency for {task.name}")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visiting:
                raise ValueError(f"AudioSR task dependency cycle at {name}")
            if name not in visited:
                visiting.add(name)
                for required in nodes[name].requires:
                    visit(required)
                visiting.remove(name)
                visited.add(name)

        for name in nodes:
            visit(name)
        return nodes

    def run(self) -> set[str]:
        nodes = self._check_graph()
        done: set[str] = set()
        for task in self.tasks:
            if task.validate(task.checkpoint):
                done.add(task.name)
                self.report(Event(task.name, "resumed", task.resource))
        pending = set(nodes) - done
        running: dict[Future, tuple[Task, str, float]] = {}
        busy: set[str] = set()
        fallback: set[str] = set()
        backoff = 1.0
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="audiosr-task") as pool:
            while pending or running:
                if self.cancelled.is_set():
                    raise InterruptedError("AudioSR task queue cancelled; checkpoints retained")
                ordered = sorted((nodes[name] for name in pending),
                                 key=lambda task: (-task.priority, task.name))
                admitted = False
                for task in ordered:
                    if not set(task.requires).issubset(done):
                        continue
                    resource = "cpu" if task.name in fallback else task.resource
                    if resource in busy:
                        continue
                    reserved = sum(item.reserve_ram_gib for item, _, _ in running.values())
                    physical_ok = (self.available_ram_gib() - reserved - task.reserve_ram_gib
                                   >= self.ram_floor_gib)
                    commit_ok = (self.available_commit_gib is None or
                                 self.available_commit_gib() - reserved - task.reserve_ram_gib
                                 >= self.commit_floor_gib)
                    if not commit_ok or (not physical_ok and not self.allow_paging):
                        continue
                    if not physical_ok:
                        self.report(Event(task.name, "paging-admission", resource,
                                          detail=f"available_ram_gib={self.available_ram_gib():.2f}"))
                    action = task.cpu_fallback if task.name in fallback else task.action
                    if action is None:
                        raise RuntimeError(f"Missing fallback action for {task.name}")
                    future = pool.submit(action)
                    running[future] = (task, resource, time.monotonic())
                    busy.add(resource)
                    pending.remove(task.name)
                    admitted = True
                    self.report(Event(task.name, "started", resource))
                if admitted:
                    backoff = 1.0
                if not running:
                    if not pending:
                        break
                    if any(set(nodes[name].requires).issubset(done) for name in pending):
                        self.report(Event("queue", "memory-backoff", "io",
                                          detail=f"available_ram_gib={self.available_ram_gib():.2f}"))
                        self.cancelled.wait(backoff)
                        backoff = min(30.0, backoff * 2.0)
                        continue
                    raise RuntimeError("AudioSR queue has unsatisfied dependencies")
                finished, _ = wait(running, timeout=1.0, return_when=FIRST_COMPLETED)
                for future in finished:
                    task, resource, started = running.pop(future)
                    busy.remove(resource)
                    elapsed = time.monotonic() - started
                    try:
                        future.result()
                        if not task.validate(task.checkpoint):
                            raise RuntimeError("Output checkpoint did not validate")
                    except Exception as exc:
                        if resource == "gpu" and task.cpu_fallback is not None:
                            fallback.add(task.name)
                            pending.add(task.name)
                            self.report(Event(task.name, "cpu-fallback", resource,
                                              elapsed, f"{type(exc).__name__}: {exc}"))
                            continue
                        self.report(Event(task.name, "failed", resource,
                                          elapsed, f"{type(exc).__name__}: {exc}"))
                        raise
                    done.add(task.name)
                    self.report(Event(task.name, "completed", resource, elapsed))
        return done
