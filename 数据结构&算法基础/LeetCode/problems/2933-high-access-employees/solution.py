from collections import defaultdict


class Solution:
    def findHighAccessEmployees(self, access_times):
        times = defaultdict(list)
        for name, stamp in access_times:
            times[name].append(int(stamp[:2]) * 60 + int(stamp[2:]))
        out = []
        for name, values in times.items():
            values.sort()
            if any(values[i] - values[i - 2] < 60 for i in range(2, len(values))):
                out.append(name)
        return out
