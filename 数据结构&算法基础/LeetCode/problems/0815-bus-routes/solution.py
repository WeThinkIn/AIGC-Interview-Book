from collections import defaultdict, deque


class Solution:
    def numBusesToDestination(self, routes, source, target):
        if source == target:
            return 0
        routes_by_stop = defaultdict(list)
        for i, line in enumerate(routes):
            for stop in line:
                routes_by_stop[stop].append(i)
        used = set()
        q = deque([(source, 0)])
        while q:
            stop, d = q.popleft()
            for i in routes_by_stop.pop(stop, ()):
                if i in used:
                    continue
                used.add(i)
                for x in routes[i]:
                    if x == target:
                        return d + 1
                    if x in routes_by_stop:
                        q.append((x, d + 1))
        return -1
