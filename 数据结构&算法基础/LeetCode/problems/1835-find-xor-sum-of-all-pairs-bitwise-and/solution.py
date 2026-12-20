from functools import reduce
from operator import xor


class Solution:
    def getXORSum(self, arr1, arr2):
        return reduce(xor, arr1) & reduce(xor, arr2)
