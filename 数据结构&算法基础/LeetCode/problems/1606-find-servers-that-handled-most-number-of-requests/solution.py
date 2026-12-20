from heapq import heappop, heappush


class Solution:
    def busiestServers(self, k, arrival, load):
        available = list(range(k))
        busy = []
        counts = [0] * k
        for i, (start, duration) in enumerate(zip(arrival, load)):
            while busy and busy[0][0] <= start:
                _, server = heappop(busy)
                heappush(available, i + (server - i) % k)
            if not available:
                continue
            server = heappop(available) % k
            counts[server] += 1
            heappush(busy, (start + duration, server))
        best = max(counts)
        return [i for i, v in enumerate(counts) if v == best]
