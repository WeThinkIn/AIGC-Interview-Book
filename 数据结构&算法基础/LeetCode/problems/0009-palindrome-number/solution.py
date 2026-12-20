class Solution:
    def isPalindrome(self, x: int) -> bool:
        if x < 0 or (x and x % 10 == 0):
            return False
        suffix = 0
        while x > suffix:
            x, last = divmod(x, 10)
            suffix = 10 * suffix + last
        return x == suffix or x == suffix // 10
