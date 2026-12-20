class Solution:
    def numComponents(self, head, nums):
        selected = set(nums)
        count = 0
        while head:
            if head.val in selected and (
                not head.next or head.next.val not in selected
            ):
                count += 1
            head = head.next
        return count
