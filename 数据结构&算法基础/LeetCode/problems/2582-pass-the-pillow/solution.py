class Solution:
    def passThePillow(self, n, time):
        rounds, offset = divmod(time, n - 1)
        return n - offset if rounds % 2 else 1 + offset
