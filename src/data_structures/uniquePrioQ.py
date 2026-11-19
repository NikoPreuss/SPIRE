import heapq


class UniquePriorityQueue:
    """Min-priority queue with at most one live entry per task.

    put() lowers a task's priority by pushing a new (priority, task) tuple; the
    task's older tuple becomes stale and is skipped by get(). Once the heap
    exceeds `threshold`, it is rebuilt from its live entries and the threshold
    is set to factor * (live entries), so stale entries never make up more than
    about half of the heap. Rebuilding costs amortized O(factor / (factor - 1))
    per push and does not change the pop order.

    Live entries are recognized by identity: put() stores the same priority
    object in the tuple and in entry_finder, so an older tuple with an equal
    priority value is dropped as stale.
    """

    factor = 2.0
    min_threshold = 1024

    def __init__(self):
        self.heap = []
        self.entry_finder = {}
        self.threshold = self.min_threshold

    def empty(self):
        return not self.entry_finder

    def put(self, item):
        priority, task = item

        old_priority = self.entry_finder.get(task)

        if old_priority is None or priority < old_priority:
            self.entry_finder[task] = priority
            heapq.heappush(self.heap, (priority, task))
            if len(self.heap) > self.threshold:
                self._compact()

    def get(self):
        while self.heap:
            priority, task = heapq.heappop(self.heap)

            current_priority = self.entry_finder.get(task)

            if current_priority == priority:
                del self.entry_finder[task]
                return priority, task

        raise KeyError("pop from an empty priority queue")

    def _compact(self):
        live = self.entry_finder
        kept = [entry for entry in self.heap if live.get(entry[1]) is entry[0]]
        assert len(kept) == len(live)

        heapq.heapify(kept)
        self.heap = kept
        self.threshold = max(self.min_threshold, int(self.factor * len(kept)))
