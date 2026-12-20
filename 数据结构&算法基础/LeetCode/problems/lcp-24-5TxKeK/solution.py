from heapq import heappush, heappop


class Solution:
    def numsGame(self, nums):
        low, high = [], []
        small = large = 0
        out = []
        for i, v in enumerate(nums):
            x = v - i
            if not low or x <= -low[0]:
                heappush(low, -x)
                small += x
            else:
                heappush(high, x)
                large += x
            if len(low) > len(high) + 1:
                y = -heappop(low)
                heappush(high, y)
                small -= y
                large += y
            elif len(low) < len(high):
                y = heappop(high)
                heappush(low, -y)
                large -= y
                small += y
            diff = len(low) - len(high)
            out.append((large - small - low[0] * diff) % 1000000007)
        return out
