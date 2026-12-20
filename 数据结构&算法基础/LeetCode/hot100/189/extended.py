class Solution:
    def rotate(self, nums, k):
        n = len(nums)
        k %= n
        if not k:
            return
        if k <= n - k:
            tail = nums[-k:]
            del nums[-k:]
            nums[:0] = tail
        else:
            cut = n - k
            head = nums[:cut]
            del nums[:cut]
            nums.extend(head)
