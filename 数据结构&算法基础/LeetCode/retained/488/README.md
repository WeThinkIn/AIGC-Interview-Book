# 488. 祖玛游戏

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/488/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把对称局面合并，先搜索能立刻消除的落点

整条球列镜像翻转不会改变最少用球数，因此缓存中只保留正反两种字符串中字典序较小的一种。先尝试能立即消除的落点，再试补成一对和拆开同色对的落点。若某种颜色在桌面和手中合计不足三颗，直接判定这个状态无解。设状态数为 S，含手牌的最大串长为 L，每个落点的消除与构串最坏需要 O(L²)，五种颜色下保守计时 O(S·L³)，缓存空间 O(S·L)。

该 Python 3 版本已通过 3 组公开样例和 68 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from functools import cache


class Solution:
    def findMinStep(self, board, hand):
        bad = len(hand) + 1

        @cache
        def solve(s, h):
            if not s:
                return 0
            if not h:
                return bad
            lower = 0
            for c in set(s):
                missing = 3 - s.count(c)
                if missing > 0:
                    if h.count(c) < missing:
                        return bad
                    lower += missing
            best = bad
            choices = []
            for c in set(h):
                rest = h.replace(c, "", 1)
                for i, v in enumerate(s):
                    if i and s[i - 1] == c:
                        continue
                    if v == c and i + 1 < len(s) and s[i + 1] == c:
                        a, b = i, i + 2
                        while a and b < len(s) and s[a - 1] == s[b]:
                            x, y = a - 1, b + 1
                            if x and s[x - 1] == s[b]:
                                x -= 1
                            if y < len(s) and s[y] == s[b]:
                                y += 1
                            if (a - x) + (y - b) < 3:
                                break
                            a, b = x, y
                        t = s[:a] + s[b:]
                        best = min(best, 1 + solve(min(t, t[::-1]), rest))
                        if best == max(lower, 1):
                            return best
                    elif v == c or (i and s[i - 1] == v):
                        choices.append((s[:i] + c + s[i:], rest))
            if best <= 2:
                return best
            for t, rest in choices:
                best = min(best, 1 + solve(min(t, t[::-1]), rest))
                if best == max(2, lower):
                    break
            return best

        result = solve(board, "".join(sorted(hand)))
        return result if result < bad else -1
```
