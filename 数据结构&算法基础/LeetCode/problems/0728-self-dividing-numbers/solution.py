class Solution:
    def selfDividingNumbers(self, left, right):
        def valid(x):
            y = x
            while y:
                y, d = divmod(y, 10)
                if d == 0 or x % d:
                    return False
            return True

        return [x for x in range(left, right + 1) if valid(x)]
