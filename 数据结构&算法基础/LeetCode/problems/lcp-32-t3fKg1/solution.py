from bisect import bisect_left


class Solution:
    def processTasks(self, tasks: list[list[int]]) -> int:
        tasks.sort(key=lambda t: t[1])
        # 三元组为选中区间的左右端和截至这段的总开机时长。
        chosen = [(-2, -2, 0)]
        for start, end, duration in tasks:
            idx = bisect_left(chosen, (start,)) - 1
            _, right, total = chosen[idx]
            covered = chosen[-1][2] - total + max(0, right - start + 1)
            missing = duration - covered
            if missing <= 0:
                continue
            while end - chosen[-1][1] <= missing:
                lo, hi, _ = chosen.pop()
                missing += hi - lo + 1
            chosen.append((end - missing + 1, end, chosen[-1][2] + missing))
        return chosen[-1][2]
