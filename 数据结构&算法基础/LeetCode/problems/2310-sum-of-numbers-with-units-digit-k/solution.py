class Solution:
    def minimumNumbers(self, num, k):
        if num == 0:
            return 0
        for count in range(1, 11):
            if count * k <= num and (num - count * k) % 10 == 0:
                return count
        return -1
