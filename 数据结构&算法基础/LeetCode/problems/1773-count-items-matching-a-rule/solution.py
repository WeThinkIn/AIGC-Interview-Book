class Solution:
    def countMatches(self, items, ruleKey, ruleValue):
        col = {"type": 0, "color": 1, "name": 2}[ruleKey]
        return sum(row[col] == ruleValue for row in items)
