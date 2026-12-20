class Solution:
    def sumOfThree(self, num):
        mid, rem = divmod(num, 3)
        return [] if rem else [mid - 1, mid, mid + 1]
