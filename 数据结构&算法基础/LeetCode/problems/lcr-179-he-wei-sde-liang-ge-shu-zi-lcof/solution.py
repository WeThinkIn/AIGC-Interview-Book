class Solution:
    def twoSum(self, price, target):
        i, j = 0, len(price) - 1
        while i < j:
            total = price[i] + price[j]
            if total == target:
                return [price[i], price[j]]
            if total < target:
                i += 1
            else:
                j -= 1
        return []
