class Solution:
    def hasCycle(self, head) -> bool:
        if not head:
            return False
        anchor = head
        p = head.next
        size = used = 1
        while p:
            if p is anchor:
                return True
            if used == size:
                anchor = p
                size *= 2
                used = 0
            p = p.next
            used += 1
        return False
