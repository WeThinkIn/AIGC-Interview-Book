class Solution:
    def minimumOperations(self, leaves):
        red = int(leaves[0] == "y")
        yellow = last = len(leaves) + 1
        for i in range(1, len(leaves)):
            c = leaves[i]
            last = min(last, yellow) + (c == "y")
            yellow = min(yellow, red) + (c == "r")
            red += c == "y"
        return last
