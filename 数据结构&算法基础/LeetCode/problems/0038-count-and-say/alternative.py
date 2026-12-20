import re


class Solution:
    def countAndSay(self, n):
        term = "1"
        runs = re.compile(r"((.)\2*)")
        for _ in range(1, n):
            term = "".join(str(len(run)) + digit for run, digit in runs.findall(term))
        return term
