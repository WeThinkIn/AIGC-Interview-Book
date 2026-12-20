class Solution:
    def detectCycle(self, head):
        if not head:
            return None
        anchor = head
        cursor = head.next
        width = length = 1
        while cursor is not anchor:
            if cursor is None:
                return None
            if length == width:
                anchor = cursor
                width *= 2
                length = 0
            length += 1
            cursor = cursor.next
        a = b = head
        for _ in range(length):
            b = b.next
        while a is not b:
            a = a.next
            b = b.next
        return a
