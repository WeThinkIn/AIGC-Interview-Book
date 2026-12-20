class Solution:
    def detectCycle(self, head):
        seen = set()
        while head:
            key = id(head)
            if key in seen:
                return head
            seen.add(key)
            head = head.next
        return None
