# 1578. 使绳子变成彩色的最短时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-make-rope-colorful/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

删除部分气球使相邻颜色都不同，求最小删除时间。

## 同色连续段只留下删除代价最高的一项

对每段相同颜色，维护已扫描部分中保留气球的最大代价。出现同色气球时把较小代价计入删除总时间，保留较大的。

## 为什么成立

每个原始连续段最多保留一项，留下代价最大项可使该段删除总时间最小。每段都保留一项时相邻段颜色本就不同，所有局部最优可同时实现。

## Python 3 实现

```python
class Solution:
    def minCost(self, colors, neededTime):
        last = None
        keep = ans = 0
        for c, x in zip(colors, neededTime):
            if last == c:
                ans += min(keep, x)
                keep = max(keep, x)
            else:
                keep = x
            last = c
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单个气球的段不产生费用。代价并列时保留任意一个即可。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
