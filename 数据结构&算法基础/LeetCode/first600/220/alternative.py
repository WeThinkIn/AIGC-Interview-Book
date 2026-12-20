class Solution:
    def containsNearbyAlmostDuplicate(self, nums, indexDiff, valueDiff):
        if not indexDiff:
            return False
        if valueDiff == 0:
            last = {}
            for i, x in enumerate(nums):
                if i - last.get(x, -indexDiff - 1) <= indexDiff:
                    return True
                last[x] = i
            return False
        width = valueDiff + 1
        bucket = {}
        for i, x in enumerate(nums):
            b = x // width
            if b in bucket:
                return True
            if b - 1 in bucket and x - bucket[b - 1] < width:
                return True
            if b + 1 in bucket and bucket[b + 1] - x < width:
                return True
            bucket[b] = x
            if i >= indexDiff:
                del bucket[nums[i - indexDiff] // width]
        return False
