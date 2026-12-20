# 1563. 石子游戏 V

[力扣中国站原题](https://leetcode.cn/problems/stone-game-v/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每次将石子分成两行，较小和的一行留下并得分，等和时自行选择，求最高累计分数。

## 用单调分界和区间最优前后缀加速博弈

固定左端，右端逐步增加。用单调指针找出左段和不超过总和一半的最远切点。分界两侧分别查询保留左段和右段可获得的最大总收益。

## 为什么成立

石子均为正，左段和随切点严格递增，右端延伸时合法左段的界限不会后退。对每个保留段，把自身和与后续最优分数相加，按相同左端或相同右端维护最大值，即能一次覆盖一侧全部切法。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def stoneGameV(self, stoneValue):
        n = len(stoneValue)
        p = list(accumulate(stoneValue, initial=0))
        left = [[0] * n for _ in range(n)]
        right = [[0] * n for _ in range(n)]
        ans = 0
        for i in range(n - 1, -1, -1):
            left[i][i] = right[i][i] = stoneValue[i]
            mid = i
            for j in range(i + 1, n):
                total = p[j + 1] - p[i]
                while mid < j and 2 * (p[mid + 1] - p[i]) <= total:
                    mid += 1
                ans = left[i][mid - 1] if mid > i else 0
                start = mid if 2 * (p[mid] - p[i]) == total else mid + 1
                if start <= j:
                    ans = max(ans, right[start][j])
                left[i][j] = max(left[i][j - 1], ans + total)
                right[i][j] = max(right[i + 1][j], ans + total)
        return ans
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

等和切点必须同时计入两侧选择。单块石子不能继续切分，后续得分为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
