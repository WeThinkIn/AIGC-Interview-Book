class Solution:
    def modifyString(self, s):
        row = list(s)
        for i, x in enumerate(row):
            if x == "?":
                a = row[i - 1] if i else ""
                b = row[i + 1] if i + 1 < len(row) else ""
                row[i] = next(c for c in "abc" if c != a and c != b)
        return "".join(row)
