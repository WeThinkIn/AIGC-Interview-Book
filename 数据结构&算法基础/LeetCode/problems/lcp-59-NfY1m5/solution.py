from heapq import heappop, heappush


class Solution:
    def buildBridge(self, num, wood):
        x, y = wood[0]
        left, right = [-x], [x]
        lo = hi = ans = 0
        previous = y - x
        for i in range(1, len(wood)):
            x, y = wood[i]
            lo -= y - x
            hi += previous
            previous = y - x
            a, b = lo - left[0], hi + right[0]
            if x < a:
                ans += a - x
                heappop(left)
                heappush(left, lo - x)
                heappush(left, lo - x)
                heappush(right, a - hi)
            elif x > b:
                ans += x - b
                heappop(right)
                heappush(right, x - hi)
                heappush(right, x - hi)
                heappush(left, lo - b)
            else:
                heappush(left, lo - x)
                heappush(right, x - hi)
        return ans
