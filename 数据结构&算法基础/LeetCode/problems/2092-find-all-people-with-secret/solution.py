from collections import defaultdict


class Solution:
    def findAllPeople(self, n, meetings, firstPerson):
        known = {0, firstPerson}
        schedule = defaultdict(list)
        for x, y, t in meetings:
            schedule[t].append((x, y))
        for t in sorted(schedule):
            graph = defaultdict(list)
            for x, y in schedule[t]:
                graph[x].append(y)
                graph[y].append(x)
            q = [x for x in graph if x in known]
            for x in q:
                for y in graph[x]:
                    if y not in known:
                        known.add(y)
                        q.append(y)
        return list(known)
