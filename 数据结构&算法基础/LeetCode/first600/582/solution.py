from collections import defaultdict


class Solution:
    def killProcess(self, pid, ppid, kill):
        children = defaultdict(list)
        for child, parent in zip(pid, ppid):
            children[parent].append(child)
        out = [kill]
        for node in out:
            out.extend(children.get(node, ()))
        return out
