from collections import defaultdict, Counter


class Solution:
    def invalidTransactions(self, transactions):
        groups = defaultdict(list)
        bad = bytearray(len(transactions))
        for i, t in enumerate(transactions):
            who, when, cash, city = t.split(",")
            if int(cash) > 1000:
                bad[i] = 1
            groups[who].append((int(when), city, i))
        for rows in groups.values():
            rows.sort()
            a = b = 0
            count = Counter()
            for t, city, i in rows:
                while b < len(rows) and rows[b][0] <= t + 60:
                    count[rows[b][1]] += 1
                    b += 1
                while rows[a][0] < t - 60:
                    count[rows[a][1]] -= 1
                    a += 1
                if b - a > count[city]:
                    bad[i] = 1
        return [v for i, v in enumerate(transactions) if bad[i]]
