from bisect import bisect_right
from collections import defaultdict


class TimeMap:
    def __init__(self):
        self.history = defaultdict(list)

    def set(self, key, value, timestamp):
        self.history[key].append((timestamp, value))

    def get(self, key, timestamp):
        entries = self.history.get(key)
        if not entries:
            return ""
        i = bisect_right(entries, timestamp, key=lambda row: row[0])
        return entries[i - 1][1] if i else ""
