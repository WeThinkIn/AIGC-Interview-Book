class Solution:
    def minimumEffort(self, tasks):
        tasks.sort(key=lambda pair: pair[1] - pair[0])
        need = 0
        for actual, minimum in tasks:
            need = max(minimum, actual + need)
        return need
