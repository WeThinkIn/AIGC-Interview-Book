from collections import defaultdict


class Solution:
    def minJumps(self, arr):
        n = len(arr)
        at = defaultdict(list)
        for i, x in enumerate(arr):
            if 0 < i < n - 1 and arr[i - 1] == x == arr[i + 1]:
                continue
            at[x].append(i)
        seen = bytearray(n)
        seen[0] = 1
        q = [0]
        steps = 0
        while q:
            nxt = []
            for i in q:
                if i == n - 1:
                    return steps
                candidates = at.pop(arr[i], [])
                candidates.extend((i - 1, i + 1))
                for j in candidates:
                    if 0 <= j < n and not seen[j]:
                        seen[j] = 1
                        nxt.append(j)
            q = nxt
            steps += 1
        return -1
