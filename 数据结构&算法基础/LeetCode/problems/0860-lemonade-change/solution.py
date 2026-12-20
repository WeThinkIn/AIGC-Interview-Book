class Solution:
    def lemonadeChange(self, bills):
        five = ten = 0
        for paid in bills:
            if paid == 5:
                five += 1
            elif paid == 10:
                five -= 1
                ten += 1
            elif ten:
                ten -= 1
                five -= 1
            else:
                five -= 3
            if five < 0:
                return False
        return True
