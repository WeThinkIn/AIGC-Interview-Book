class Solution:
    def balancedSplits(self, s: str, queries: list[str]) -> list[int]:
        first, last = {}, {}
        for i, ch in enumerate(s):
            first.setdefault(ch, i)
            last[ch] = i
        cache = {}
        for query in set(queries):
            low, high = query
            points = []
            for ch, pos in first.items():
                if low <= ch <= high:
                    points.extend((pos, last[ch]))
            count = len(points) // 2
            if count == 0:
                cache[query] = 0
                continue
            points.sort()
            # 每个字母首次进入左边、最后离开右边时，各贡献一个事件。
            candidate = points[count - 1]
            cache[query] = candidate if candidate < points[count] and candidate < len(s) - 1 else -1
        return [cache[q] for q in queries]
