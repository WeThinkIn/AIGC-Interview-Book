class Solution:
    def sumOfNumberAndReverse(self, num):
        for x in range(num // 2, num + 1):
            if x + int(str(x)[::-1]) == num:
                return True
        return False
