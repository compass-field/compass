"""Stage ledger for the discrete field state z = (k, m) (Paper Sec. 3.2).

The ledger m holds all task memory: instance identities, per-category quotas
and counts, the active target, and retry budgets. The non-target set N_z is
recomputed from it, so memory changes the potential rather than the policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TaskLedger:
    """Task-agnostic stage ledger: stage progress, quotas, retry budgets, and N_z.

    Attributes:
        instances: Map from instance id to its category.
        quotas: Required number of completed instances per category. When
            empty, the task is complete once every instance is completed.
        counts: Number of completed instances per category.
        completed_ids: Ids of instances whose completion has been recorded.
        active_target_id: Instance currently being manipulated, if any.
        stage_index: Number of completions recorded so far.
        retry_counts: Retries used per stage key.
        max_retries: Retry budget per stage key.
    """

    instances: dict[str, str] = field(default_factory=dict)
    quotas: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    completed_ids: set[str] = field(default_factory=set)
    active_target_id: str | None = None
    stage_index: int = 0
    retry_counts: dict[str, int] = field(default_factory=dict)
    max_retries: int = 3

    def __post_init__(self) -> None:
        for category in self.quotas:
            self.counts.setdefault(category, 0)

    def remaining_quota(self, category: str) -> int:
        """Return the number of items still required for ``category`` (0 if it has no quota)."""
        if category not in self.quotas:
            return 0
        return max(0, int(self.quotas[category]) - int(self.counts.get(category, 0)))

    def is_complete(self) -> bool:
        """Return True when every quota is met, or, without quotas, every instance is completed."""
        if self.quotas:
            return all(self.remaining_quota(cat) == 0 for cat in self.quotas)
        return set(self.instances).issubset(self.completed_ids)

    def non_target_ids(self) -> set[str]:
        """Recompute the non-target set N_z for the current field state.

        With quotas, every pending instance of a category whose quota is met is
        a non-target. Without quotas, every pending instance other than the
        active target is a non-target while a target is active.

        Returns:
            Ids of the pending instances the arm must avoid.
        """
        non_targets: set[str] = set()
        for inst_id, category in self.instances.items():
            if inst_id in self.completed_ids or inst_id == self.active_target_id:
                continue
            if self.quotas:
                if self.remaining_quota(category) == 0:
                    non_targets.add(inst_id)
            elif self.active_target_id is not None:
                non_targets.add(inst_id)
        return non_targets

    def record_completion(self, instance_id: str) -> None:
        """Record an instance as completed once measured evidence confirms it.

        Increments the category count and the stage index and clears the active
        target if it matches. Repeated calls for the same instance are ignored.

        Raises:
            KeyError: If ``instance_id`` is not a known instance.
        """
        if instance_id not in self.instances:
            raise KeyError(f"Unknown instance id: {instance_id}")
        if instance_id in self.completed_ids:
            return
        category = self.instances[instance_id]
        self.completed_ids.add(instance_id)
        self.counts[category] = self.counts.get(category, 0) + 1
        self.stage_index += 1
        if self.active_target_id == instance_id:
            self.active_target_id = None

    def record_retry(self, stage_key: str) -> bool:
        """Consume one retry for ``stage_key``.

        Returns:
            True if the retry is within the budget ``max_retries``.
        """
        used = self.retry_counts.get(stage_key, 0) + 1
        self.retry_counts[stage_key] = used
        return used <= self.max_retries
