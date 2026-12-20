class Solution:
    def swapNodes(self, head, k):
        left = head
        for _ in range(k - 1):
            left = left.next
        lead = left
        right = head
        while lead.next:
            lead = lead.next
            right = right.next
        left.val, right.val = right.val, left.val
        return head
