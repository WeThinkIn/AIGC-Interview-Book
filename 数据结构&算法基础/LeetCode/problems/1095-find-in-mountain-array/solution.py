class Solution:
    def findInMountainArray(self, target, mountainArr):
        get = mountainArr.get
        n = mountainArr.length()
        l, r = 1, n - 2
        while l < r:
            mid = (l + r) // 2
            if get(mid) < get(mid + 1):
                l = mid + 1
            else:
                r = mid
        peak = l
        for l, r, increasing in ((0, peak, True), (peak + 1, n - 1, False)):
            while l <= r:
                mid = (l + r) // 2
                value = get(mid)
                if value == target:
                    return mid
                if (value < target) == increasing:
                    l = mid + 1
                else:
                    r = mid - 1
        return -1
