class Solution:
    def timeRequiredToBuy(self, tickets, k):
        last = tickets[k]
        return sum(min(x, last - (i > k)) for i, x in enumerate(tickets))
