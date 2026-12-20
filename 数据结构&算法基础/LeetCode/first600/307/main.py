class NumArray:
    def __init__(self, nums):
        self.a = nums[:]
        self.bit = [0] + nums[:]
        for i in range(1, len(self.bit)):
            j = i + (i & -i)
            if j < len(self.bit):
                self.bit[j] += self.bit[i]

    def update(self, index, val):
        diff = val - self.a[index]
        self.a[index] = val
        i = index + 1
        while i < len(self.bit):
            self.bit[i] += diff
            i += i & -i

    def _sum(self, i):
        total = 0
        while i:
            total += self.bit[i]
            i -= i & -i
        return total

    def sumRange(self, left, right):
        return self._sum(right + 1) - self._sum(left)
