class Solution:
    def latestTimeCatchTheBus(self, buses, passengers, capacity):
        buses.sort()
        passengers.sort()
        j = 0
        for t in buses:
            seats = capacity
            while seats and j < len(passengers) and passengers[j] <= t:
                j += 1
                seats -= 1
        ans = buses[-1] if seats else passengers[j - 1]
        while j and passengers[j - 1] == ans:
            j -= 1
            ans -= 1
        return ans
