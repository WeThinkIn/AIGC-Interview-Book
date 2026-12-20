from bisect import bisect_left, bisect_right


class Solution:
    def countTarget(self, scores, target):
        return bisect_right(scores, target) - bisect_left(scores, target)
