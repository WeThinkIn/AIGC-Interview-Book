class Solution:
    def isPalindrome(self, x: int) -> bool:
        if x < 0:
            return False
        place = 1
        while place * 10 <= x:
            place *= 10
        while place >= 10:
            if x // place != x % 10:
                return False
            x = x % place // 10
            place //= 100
        return True
