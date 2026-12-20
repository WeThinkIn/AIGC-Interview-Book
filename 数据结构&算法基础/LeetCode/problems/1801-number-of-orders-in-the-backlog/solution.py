from heapq import heappush, heappop


class Solution:
    def getNumberOfBacklogOrders(self, orders):
        buy, sell = [], []
        for p, num, side in orders:
            other = sell if side == 0 else buy
            limit = p if side == 0 else -p
            while num and other and other[0][0] <= limit:
                item = other[0]
                if item[1] > num:
                    item[1] -= num
                    num = 0
                else:
                    num -= heappop(other)[1]
            if num:
                heappush(buy if side == 0 else sell, [-limit, num])
        return (sum(x[1] for x in buy) + sum(x[1] for x in sell)) % 1000000007
