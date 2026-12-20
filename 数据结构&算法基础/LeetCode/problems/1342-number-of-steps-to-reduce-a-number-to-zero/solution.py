class Solution:
    def numberOfSteps(self, num):
        return num.bit_count() + max(0, num.bit_length() - 1)
