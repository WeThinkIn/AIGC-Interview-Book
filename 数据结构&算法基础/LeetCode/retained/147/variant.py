from bisect import bisect_right


class Solution:
    def insertionSortList(self, head):
        if not head:
            return None
        keys = []
        nodes = []
        while head:
            place = bisect_right(keys, head.val)
            keys.insert(place, head.val)
            nodes.insert(place, head)
            head = head.next
        for i in range(1, len(nodes)):
            nodes[i - 1].next = nodes[i]
        nodes[-1].next = None
        return nodes[0]
