from functools import cache


class Solution:
    def canPartitionKSubsets(self, nums, k):
        target, r = divmod(sum(nums), k)
        if r or max(nums) > target:
            return False
        a = sorted(nums, reverse=True)
        full = (1 << len(a)) - 1

        @cache
        def search(mask, room):
            if not mask:
                return True
            last = -1
            choices = mask
            while choices:
                bit = choices & -choices
                choices ^= bit
                x = a[bit.bit_length() - 1]
                if x == last or x > room:
                    continue
                if search(mask ^ bit, room - x or target):
                    return True
                if room == target or x == room:
                    return False
                last = x
            return False

        return search(full, target)
