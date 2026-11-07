"""Label access for the update stage (AGENTS.md section 3).

Selection and weighting stages never receive labels. The update stage obtains
labels only through a LabelOracle, which releases them by role and counts every
release:
  - source: labelled source training rows
  - purchased: acquired pool rows (must belong to pool and stay within budget)
  - development evaluation: tuning labels on development splits (counted separately)

Official test labels are outside the training parquet and cannot be requested.
"""

import numpy as np
import pyarrow.parquet as pq

ROLES = ("source", "purchased", "development evaluation")


class LabelOracle:
    """Gatekeeper enforcing label isolation, role verification, and budget limits."""

    def __init__(
        self,
        parquet,
        column,
        pool,
        budget,
        allowed_source,
        allowed_evaluation,
        *,
        posterior_swap=False,
    ):
        columns = [column, "fine_label"] if posterior_swap and column != "fine_label" else [column]
        table = pq.read_table(parquet, columns=columns)
        self._labels = table[column]
        self._posterior_swap = bool(posterior_swap)
        self._pool = {int(i) for i in pool}
        self._budget = int(budget)
        self._allowed = {
            "source": {int(i) for i in allowed_source},
            "development evaluation": {int(i) for i in allowed_evaluation},
        }
        self.released = {role: [] for role in ROLES}
        self._exchange = {}
        self._fine = None

        if self._posterior_swap:
            self._fine = table["fine_label"].to_numpy()
            source_ids = np.asarray(sorted(self._allowed["source"]), dtype=int)
            source_coarse = self._labels.take(source_ids).to_numpy()
            source_fine = self._fine[source_ids]
            for coarse_id in (1, 15):
                seen_subtypes = np.unique(source_fine[source_coarse == coarse_id])
                if len(seen_subtypes) == 0:
                    raise ValueError(f"missing coarse class {coarse_id} in allowed_source for posterior_swap")
                self._exchange[coarse_id] = int(seen_subtypes.min())

    def release(self, ids, role):
        """Release verified labels for a given role after validating permissions and budget."""
        ids = np.asarray(ids)
        if role not in ROLES:
            raise ValueError(f"unknown label role {role!r}")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate IDs in a label request")

        id_set = {int(i) for i in ids}
        if role == "purchased":
            if not id_set <= self._pool:
                raise PermissionError("purchased IDs must come from the target pool")
            if len(set(self.released["purchased"]) | id_set) > self._budget:
                raise PermissionError("purchased labels exceed the budget")
        elif not id_set <= self._allowed[role]:
            raise PermissionError(f"IDs outside the allowed {role} rows")

        self.released[role].extend(int(i) for i in ids)
        values = self._labels.take(ids).to_numpy().copy()

        if self._posterior_swap and role in ("purchased", "development evaluation"):
            fine = self._fine[ids]
            values[fine == self._exchange[1]] = 15
            values[fine == self._exchange[15]] = 1

        return values

    def is_posterior_swapped(self, ids, role):
        """Return boolean mask indicating which target IDs have swapped class labels."""
        ids = np.asarray(ids)
        if role not in ("purchased", "development evaluation"):
            raise ValueError("posterior swap mask is defined only for target roles")
        if not {int(i) for i in ids} <= set(self.released[role]):
            raise PermissionError(f"cannot query posterior swap mask before releasing {role} labels")
        if not self._posterior_swap:
            return np.zeros(len(ids), dtype=bool)

        fine = self._fine[ids]
        return (fine == self._exchange[1]) | (fine == self._exchange[15])

    def counts(self):
        """Return unique count of released labels per role."""
        return {role: len(set(rows)) for role, rows in self.released.items()}
