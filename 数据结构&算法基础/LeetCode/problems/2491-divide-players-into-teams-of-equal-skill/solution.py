from collections import Counter


class Solution:
    def dividePlayers(self, skill):
        count = Counter(skill)
        total, extra = divmod(sum(skill), len(skill) // 2)
        if extra:
            return -1
        chem = 0
        for x, c in count.items():
            y = total - x
            if count[y] != c:
                return -1
            chem += c * x * y
        return chem // 2
