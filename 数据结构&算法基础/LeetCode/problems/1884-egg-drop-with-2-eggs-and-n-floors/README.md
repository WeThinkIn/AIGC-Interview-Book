# 1884. 鸡蛋掉落-两枚鸡蛋

[力扣中国站原题](https://leetcode.cn/problems/egg-drop-with-2-eggs-and-n-floors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

用两枚鸡蛋确定最高安全楼层，求最坏情况下最少的试验次数。

## 用递减步长覆盖三角数层楼

若允许 t 次，第一次在第 t 层试，若未碎，向上增加 t−1 层再试，依次减小步长。求使三角数至少为 n 的最小 t。

## 为什么成立

第一次若碎只剩一枚鸡蛋和 t−1 次机会，至多顺序检查下面 t−1 层，所以首次跨度不超过 t。若未碎，剩余跨度上限依次减一，累加的三角数既是上界也能由该策略达到。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def twoEggDrop(self, n):
        t = (isqrt(8 * n + 1) - 1) // 2
        return t + (t * (t + 1) < 2 * n)
```

时间为 O(1)，按题设整数范围计算，辅助空间为 O(1)。

## 边界与验证

用整数平方根求出候选再比较，恰为三角数时无需多加一次。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
