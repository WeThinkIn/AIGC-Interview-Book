class Solution:
    def peopleIndexes(self, favoriteCompanies):
        groups = {}
        for i, row in enumerate(favoriteCompanies):
            for x in row:
                groups[x] = groups.get(x, 0) | 1 << i
        ans = []
        for i, row in enumerate(favoriteCompanies):
            common = groups[row[0]]
            for x in row[1:]:
                common &= groups[x]
                if common == 1 << i:
                    break
            if common == 1 << i:
                ans.append(i)
        return ans
