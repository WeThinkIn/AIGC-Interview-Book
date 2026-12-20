class Solution:
    def poorPigs(self, buckets, minutesToDie, minutesToTest):
        states = minutesToTest // minutesToDie + 1
        capacity = 1
        amount = 0
        while capacity < buckets:
            capacity *= states
            amount += 1
        return amount
