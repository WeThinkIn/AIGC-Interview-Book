# LCP 36. 最多牌组数

[力扣中国站原题](https://leetcode.cn/problems/Up5XYM/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

三张相同牌或三个连续值各一张能组成一组，求最多能凑出多少组。

## 记录前两种牌面分别开了几个顺子

对不同牌值排序。每个状态保存前两种牌面启动的顺子数。先为这些未完成的顺子各补一张，再决定从当前值开启零到两个顺子，余牌尽量凑成刻子。

## 为什么成立

三个同起点的顺子可以改为三个刻子，耗牌与组数都不变，所以每个起点最多考虑两个顺子。状态只需九种。d 为不同牌值的数量。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maxGroupNumber(self, tiles: list[int]) -> int:
        freq = Counter(tiles)
        dp = {(0, 0): 0}
        previous = -2
        for value in sorted(freq):
            if value != previous + 1:
                dp = {(0, 0): dp[0, 0]}
            available = freq[value]
            nxt = {}
            for (older, last), score in dp.items():
                free = available - older - last
                for starts in range(min(2, free) + 1):
                    key = (last, starts)
                    count = score + starts + (free - starts) // 3
                    if count > nxt.get(key, -1):
                        nxt[key] = count
            dp = nxt
            previous = value
        return dp[0, 0]
```

时间为 O(n + d log d)，辅助空间为 O(d)。

## 边界与验证

顺子在启动时已经计分，遇到断档或遍历结束时只能保留没有未完成顺子的状态。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
