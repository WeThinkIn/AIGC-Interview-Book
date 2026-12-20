class Solution:
    def canCross(self, stones):
        if stones[1] != 1:
            return False
        for i in range(2, len(stones)):
            if stones[i] - stones[i - 1] > i:
                return False
        end = stones[-1]
        land = set(stones)
        seen = {(1, 1)}
        stack = [(1, 1)]
        while stack:
            x, k = stack.pop()
            if x == end:
                return True
            for step in (k - 1, k, k + 1):
                if step > 0 and x + step in land:
                    state = (x + step, step)
                    if state not in seen:
                        stack.append(state)
                        seen.add(state)
        return False
