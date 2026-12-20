class Solution:
    def longestDiverseString(self, a, b, c):
        items = [[a, "a"], [b, "b"], [c, "c"]]
        out = []
        while True:
            items.sort(reverse=True)
            j = int(len(out) >= 2 and out[-1] == out[-2] == items[0][1])
            if items[j][0] == 0:
                break
            items[j][0] -= 1
            out.append(items[j][1])
        return "".join(out)
