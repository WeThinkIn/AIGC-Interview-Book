class Solution:
    def champagneTower(self, poured, query_row, query_glass):
        if poured == 0:
            return 0.0
        row = [float(poured)]
        for i in range(query_row):
            nxt = [0.0] * (len(row) + 1)
            for j, value in enumerate(row):
                if value > 1:
                    flow = (value - 1) * 0.5
                    nxt[j] += flow
                    nxt[j + 1] += flow
            row = nxt
        return min(1.0, row[query_glass])
