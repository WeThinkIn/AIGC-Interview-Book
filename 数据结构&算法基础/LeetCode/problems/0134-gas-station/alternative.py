from itertools import accumulate
from operator import sub


class Solution:
    def canCompleteCircuit(self, gas, cost):
        if sum(gas) < sum(cost):
            return -1
        start = low = 0
        for i, balance in enumerate(accumulate(map(sub, gas, cost)), 1):
            if balance < low:
                low, start = balance, i
        return start
