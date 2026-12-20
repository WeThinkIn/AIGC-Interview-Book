class Solution:
    def rand10(self):
        while True:
            x = (rand7() - 1) * 7 + rand7() - 1
            if x < 40:
                return x % 10 + 1
            x = (x - 40) * 7 + rand7() - 1
            if x < 60:
                return x % 10 + 1
            x = (x - 60) * 7 + rand7() - 1
            if x < 20:
                return x % 10 + 1
