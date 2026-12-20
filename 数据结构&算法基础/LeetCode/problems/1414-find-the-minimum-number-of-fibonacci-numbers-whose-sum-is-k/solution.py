class Solution:
    def findMinFibonacciNumbers(self, k):
        fib = [1, 2]
        while fib[-1] < k:
            fib.append(fib[-1] + fib[-2])
        count = 0
        for x in reversed(fib):
            if x <= k:
                k -= x
                count += 1
                if not k:
                    break
        return count
