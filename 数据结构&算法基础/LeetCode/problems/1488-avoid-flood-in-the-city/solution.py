from bisect import bisect_right


class Solution:
    def avoidFlood(self, rains):
        dry = []
        parent = [0]
        last = {}
        answer = [-1] * len(rains)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, lake in enumerate(rains):
            if not lake:
                dry.append(i)
                parent.append(len(dry))
                answer[i] = 1
            else:
                if lake in last:
                    slot = find(bisect_right(dry, last[lake]))
                    if slot == len(dry):
                        return []
                    answer[dry[slot]] = lake
                    parent[slot] = find(slot + 1)
                last[lake] = i
        return answer
