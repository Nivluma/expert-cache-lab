"""Online replacement for native 1214's read-group, then store-group order."""

from collections import Counter


class Scratch:
    """LRU with native lowest-slot tie breaking and an optional touch threshold."""

    def __init__(self, slots, threshold=1):
        if slots < 1:
            raise ValueError("scratch requires at least one slot")
        self.slots = slots
        self.threshold = threshold
        self.tick = 0
        self.seen = Counter()
        self.at = {}
        self.keys = []
        self.last = []
        self.age_sweeps = 0

    def touch(self, key, multiplicity):
        self.tick += 1
        self.count(key, multiplicity)
        slot = self.at.get(key)
        if slot is not None:
            self.last[slot] = self.tick
            self.hit(slot)
        return slot

    def count(self, key, multiplicity):
        if self.threshold > 1:
            self.seen[key] += multiplicity

    def hit(self, slot):
        pass

    def choose_victim(self):
        # range is increasing, so min keeps the lowest slot at equal ticks.
        return min(range(self.slots), key=self.last.__getitem__)

    def eligible(self, key, victim):
        return self.threshold == 1 or self.seen[key] >= self.threshold

    def placed(self, slot, multiplicity):
        pass

    def admit(self, key, multiplicity):
        full = len(self.keys) == self.slots
        if not self.eligible(key, None):
            return None
        slot = self.choose_victim() if full else len(self.keys)
        victim = self.keys[slot] if full else None
        if victim is not None:
            if not self.eligible(key, victim):
                return None
            del self.at[victim]
            self.keys[slot] = key
            self.last[slot] = self.tick
        else:
            self.keys.append(key)
            self.last.append(self.tick)
        self.at[key] = slot
        self.placed(slot, multiplicity)
        return slot, victim


class Segmented(Scratch):
    """Shared-capacity SLRU with at most four fifths protected."""

    def __init__(self, slots, promote_prompt=False):
        super().__init__(slots)
        self.protected_limit = slots * 4 // 5
        self.protected = set()
        self.promote_prompt = promote_prompt

    def hit(self, slot):
        if slot not in self.protected:
            self.protected.add(slot)
            if len(self.protected) > self.protected_limit:
                demote = min(self.protected, key=lambda s: (self.last[s], s))
                self.protected.remove(demote)
                self.last[demote] = self.tick

    def choose_victim(self):
        return min(range(self.slots), key=lambda s: (s in self.protected, self.last[s], s))

    def placed(self, slot, multiplicity):
        self.protected.discard(slot)
        if self.promote_prompt and multiplicity >= 2:
            self.hit(slot)


class AgedCounts(Scratch):
    """Exact request-local counts for resident and nonresident expert IDs."""

    def count(self, key, multiplicity):
        # Fixed rule from the archived routing study. Only scratch visits advance it.
        if self.tick % (self.slots * 4) == 0:
            self.seen = Counter({k: count // 2 for k, count in self.seen.items() if count >= 2})
            self.age_sweeps += 1
        self.seen[key] += multiplicity


class AgedLFU(AgedCounts):
    """Always admit on a miss. Evict by aged count, LRU, then slot index."""

    def choose_victim(self):
        return min(range(self.slots), key=lambda s: (self.seen[self.keys[s]], self.last[s], s))


class FrequencyGate(AgedCounts):
    """First-touch LRU while filling; then require greater frequency than the LRU victim."""

    def eligible(self, key, victim):
        return victim is None or self.seen[key] > self.seen[victim]


POLICIES = {
    "lru-1": Scratch,
    "lru-2": lambda slots: Scratch(slots, threshold=2),
    "slru": Segmented,
    "slru-multiplicity": lambda slots: Segmented(slots, promote_prompt=True),
    "aged-lfu": AgedLFU,
    "frequency-gate": FrequencyGate,
}
