from collections import Counter


class Solution:
    def goodsOrder(self, goods):
        remain = Counter(goods)
        current = []
        out = []

        def build():
            if len(current) == len(goods):
                out.append("".join(current))
                return
            for c in remain:
                if remain[c]:
                    current.append(c)
                    remain[c] -= 1
                    build()
                    remain[c] += 1
                    current.pop()

        build()
        return out
