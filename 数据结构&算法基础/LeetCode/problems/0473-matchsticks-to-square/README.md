# 473. 火柴拼正方形

[力扣中国站原题](https://leetcode.cn/problems/matchsticks-to-square/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/matchsticks-to-square/submissions/764051277/)已核对 195/195 个用例。运行时间 4 ms，击败 **98.45%**，内存 19.8 MB，击败 13.47%。 [查看同语言对比](../../官方判题.md)

判断能否将所有火柴恰好分成四组且每组长度之和相等。

## 以使用掩码逐边填满正方形

先求边长，再按长度降序尝试填满当前边。用掩码记录已用火柴，填满后开始下一边，缓存无法完成的状态。

## 为什么成立

已用火柴总长决定当前边剩余空间，故同一掩码的后续选择相同。新边彼此对称，未用的最长火柴总会属于某条边，可以把那条边放在当前构造。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def makesquare(self, matchsticks):
        total = sum(matchsticks)
        if total % 4:
            return False
        target = total // 4
        sticks = sorted(matchsticks, reverse=True)
        if sticks[0] > target:
            return False
        n = len(sticks)

        @lru_cache(None)
        def fill(mask, rest):
            if mask == (1 << n) - 1:
                return True
            previous = 0
            for i, x in enumerate(sticks):
                bit = 1 << i
                if mask & bit or x > rest or x == previous:
                    continue
                if fill(mask | bit, rest - x if rest > x else target):
                    return True
                previous = x
                if rest == target:
                    break
            return False

        return fill(0, target)
```

时间为 O(n·2ⁿ)，辅助空间为 O(2ⁿ)。

## 边界与验证

总长不是四的倍数或最长火柴超过边长时立即失败。同一层相同长度的选择只尝试一次。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
