class Solution:
    def groupThePeople(self, groupSizes):
        pending = {}
        out = []
        for i, size in enumerate(groupSizes):
            group = pending.setdefault(size, [])
            group.append(i)
            if len(group) == size:
                out.append(pending.pop(size))
        return out
