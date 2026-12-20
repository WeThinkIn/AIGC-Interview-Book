class Solution:
    def countSegments(self, s):
        count = 0
        for i, c in enumerate(s):
            if c != " " and (i == 0 or s[i - 1] == " "):
                count += 1
        return count
