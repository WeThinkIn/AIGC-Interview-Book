class Solution:
    def reverseKGroup(self, head, k):
        if k == 1:
            return head
        tail = dummy = ListNode(0)
        while head:
            group = []
            node = head
            for _ in range(k):
                if not node:
                    tail.next = head
                    return dummy.next
                group.append(node)
                node = node.next
            while group:
                tail.next = group.pop()
                tail = tail.next
            tail.next = node
            head = node
        return dummy.next
