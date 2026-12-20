class Solution:
    def averageWaitingTime(self, customers):
        end = total = 0
        for arrival, duration in customers:
            end = max(end, arrival) + duration
            total += end - arrival
        return total / len(customers)
