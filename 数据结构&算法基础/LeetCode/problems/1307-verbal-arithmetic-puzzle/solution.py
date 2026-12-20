from collections import Counter


class Solution:
    def isSolvable(self, words, result):
        if max(map(len, words)) > len(result):
            return False
        leading = {w[0] for w in words + [result] if len(w) > 1}
        columns = []
        for i, out in enumerate(reversed(result), 1):
            count = Counter(w[-i] for w in words if len(w) >= i)
            columns.append((count.most_common(), out))
        values = {}

        def solve(i, j, total, used):
            if i == len(columns):
                return total == 0
            items, out = columns[i]
            if j == len(items):
                carry, d = divmod(total, 10)
                if out in values:
                    return values[out] == d and solve(i + 1, 0, carry, used)
                if used >> d & 1 or (not d and out in leading):
                    return False
                values[out] = d
                if solve(i + 1, 0, carry, used | 1 << d):
                    return True
                del values[out]
                return False
            c, f = items[j]
            if c in values:
                return solve(i, j + 1, total + f * values[c], used)
            free = (1023 ^ used) & ~int(c in leading)
            while free:
                bit = free & -free
                free -= bit
                d = bit.bit_length() - 1
                values[c] = d
                if solve(i, j + 1, total + f * d, used | bit):
                    return True
            values.pop(c, None)
            return False

        return solve(0, 0, 0, 0)
