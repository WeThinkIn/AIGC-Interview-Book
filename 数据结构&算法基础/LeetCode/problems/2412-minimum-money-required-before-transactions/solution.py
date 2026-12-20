class Solution:
    def minimumMoney(self, transactions):
        loss = extra = 0
        for cost, cashback in transactions:
            if cost > cashback:
                loss += cost - cashback
                extra = max(extra, cashback)
            else:
                extra = max(extra, cost)
        return loss + extra
