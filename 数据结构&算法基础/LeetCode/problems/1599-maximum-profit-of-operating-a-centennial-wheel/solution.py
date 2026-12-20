class Solution:
    def minOperationsMaxProfit(self, customers, boardingCost, runningCost):
        if 4 * boardingCost <= runningCost:
            return -1
        waiting = profit = best = 0
        answer = -1
        for turn, x in enumerate(customers, 1):
            waiting += x
            ride = min(4, waiting)
            waiting -= ride
            profit += ride * boardingCost - runningCost
            if profit > best:
                best, answer = profit, turn
        full, rest = divmod(waiting, 4)
        turn = len(customers) + full
        profit += full * (4 * boardingCost - runningCost)
        if profit > best:
            best, answer = profit, turn
        if profit + rest * boardingCost - runningCost > best:
            answer = turn + 1
        return answer
