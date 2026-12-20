class Solution:
    def pairSum(self, head):
        prev = None
        slow = fast = head
        while fast:
            fast = fast.next.next
            nxt = slow.next
            slow.next = prev
            prev = slow
            slow = nxt
        ans = 0
        rest = slow
        while prev:
            ans = max(ans, prev.val + slow.val)
            nxt = prev.next
            prev.next = rest
            rest = prev
            prev = nxt
            slow = slow.next
        return ans
