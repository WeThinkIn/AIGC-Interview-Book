class Solution:
    def splitListToParts(self, head, k):
        size = 0
        p = head
        while p:
            size += 1
            p = p.next
        width, extra = divmod(size, k)
        out = []
        for i in range(k):
            out.append(head)
            count = width + (i < extra)
            if not count:
                continue
            for _ in range(count - 1):
                head = head.next
            head.next, head = None, head.next
        return out
