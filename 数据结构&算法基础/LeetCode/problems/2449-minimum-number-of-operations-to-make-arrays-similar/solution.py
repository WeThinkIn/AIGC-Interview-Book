class Solution:
    def makeSimilar(self, nums, target):
        def order(x):
            return (x % 2, x)

        nums.sort(key=order)
        target.sort(key=order)
        return sum(x - y for x, y in zip(nums, target) if x > y) // 2
