from itertools import groupby


class Solution:
    def countAndSay(self, n: int) -> str:
        text = "1"
        for _ in range(n - 1):
            parts = []
            for digit, run in groupby(text):
                parts.append(str(len(list(run))))
                parts.append(digit)
            text = "".join(parts)
        return text
