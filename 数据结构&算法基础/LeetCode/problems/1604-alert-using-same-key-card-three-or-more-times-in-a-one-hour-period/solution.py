from collections import defaultdict


class Solution:
    def alertNames(self, keyName, keyTime):
        times = defaultdict(list)
        for name, t in zip(keyName, keyTime):
            times[name].append(int(t[:2]) * 60 + int(t[3:]))
        ans = []
        for name, row in times.items():
            if len(row) < 3:
                continue
            row.sort()
            if any(row[i] - row[i - 2] <= 60 for i in range(2, len(row))):
                ans.append(name)
        return sorted(ans)
