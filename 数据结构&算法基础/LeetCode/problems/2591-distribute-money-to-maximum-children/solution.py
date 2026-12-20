class Solution:
    def distMoney(self, money, children):
        if money < children:
            return -1
        extra = money - children
        full = min(extra // 7, children)
        left = extra - 7 * full
        if full == children and left:
            return full - 1
        if full == children - 1 and left == 3:
            return full - 1
        return full
