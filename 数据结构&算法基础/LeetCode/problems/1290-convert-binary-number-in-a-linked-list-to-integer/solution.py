class Solution:
    def getDecimalValue(self, head):
        ans = 0
        while head:
            ans = ans * 2 + head.val
            head = head.next
        return ans
