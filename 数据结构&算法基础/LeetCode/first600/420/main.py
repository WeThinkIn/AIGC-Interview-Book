from itertools import groupby


class Solution:
    def strongPasswordChecker(self, password):
        n = len(password)
        missing = (
            3
            - int(any(c.islower() for c in password))
            - int(any(c.isupper() for c in password))
            - int(any(c.isdigit() for c in password))
        )
        if n < 6:
            return max(missing, 6 - n)
        runs = [sum(1 for _ in group) for _, group in groupby(password)]
        changes = sum(v // 3 for v in runs)
        if n <= 20:
            return max(missing, changes)
        remove = left = n - 20
        for r in (0, 1):
            count = sum(v >= 3 and v % 3 == r for v in runs)
            take = min(count, left // (r + 1))
            changes -= take
            left -= take * (r + 1)
        changes = max(0, changes - left // 3)
        return remove + max(missing, changes)
