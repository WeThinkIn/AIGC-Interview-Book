from operator import attrgetter


class Solution:
    def mergeKLists(self, lists):
        nodes = []
        for p in lists:
            while p:
                nodes.append(p)
                p = p.next
        if not nodes:
            return None
        nodes.sort(key=attrgetter("val"))
        tail = None
        for p in reversed(nodes):
            p.next = tail
            tail = p
        return tail
