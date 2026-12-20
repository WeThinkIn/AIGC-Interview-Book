# 1510. 石子游戏 IV

[力扣中国站原题](https://leetcode.cn/problems/stone-game-iv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

两人轮流取走正平方数个石子，无法继续者输，判断先手能否获胜。

## 从必败局面反向标记可获胜的局面

按剩余石子数从少到多扫描。如果某个规模仍未被标记为必胜，就标记所有能一步走到它的更大局面。

## 为什么成立

所有合法操作只会转向更小规模。扫描到某个未标记位置时，已知它不能走到任何更小的必败局面，因此它自己必败。反向加平方数得到的都是必胜状态。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def winnerSquareGame(self, n):
        win = bytearray(n + 1)
        for i in range(n):
            if not win[i]:
                for j in range(1, isqrt(n - i) + 1):
                    win[i + j * j] = 1
        return bool(win[n])
```

时间为 O(n√n) 最坏，辅助空间为 O(n)。

## 边界与验证

零个石子是初始必败局面。只允许取正平方数，不含零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

极小化极大 · 数学 · 动态规划 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
