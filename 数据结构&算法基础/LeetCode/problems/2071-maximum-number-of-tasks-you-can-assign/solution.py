from collections import deque


class Solution:
    def maxTaskAssign(self, tasks, workers, pills, strength):
        tasks = sorted(tasks)
        workers = sorted(workers)

        def ok(k):
            left = pills
            ready = deque()
            i = 0
            for j in range(len(workers) - k, len(workers)):
                x = workers[j]
                while i < k and tasks[i] <= x + strength:
                    ready.append(tasks[i])
                    i += 1
                if not ready:
                    return False
                if ready[0] <= x:
                    ready.popleft()
                elif left:
                    left -= 1
                    ready.pop()
                else:
                    return False
            return True

        lo, hi = 0, min(len(tasks), len(workers))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if ok(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo
