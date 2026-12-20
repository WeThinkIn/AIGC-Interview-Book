from collections import Counter, deque
from heapq import heapify, heappop, heappush


class Solution:
    def rearrangeString(self, s, k):
        if k <= 1:
            return s
        q = [(-v, c) for c, v in Counter(s).items()]
        heapify(q)
        cool = deque()
        out = []
        for i in range(len(s)):
            while cool and cool[0][0] <= i:
                _, left, c = cool.popleft()
                heappush(q, (left, c))
            if not q:
                return ""
            left, c = heappop(q)
            out.append(c)
            if left < -1:
                cool.append((i + k, left + 1, c))
        return "".join(out)
