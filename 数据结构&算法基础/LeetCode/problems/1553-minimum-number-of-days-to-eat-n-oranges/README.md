# 1553. 吃掉 N 个橘子的最少天数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-days-to-eat-n-oranges/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每天可以吃一个橘子，或在满足整除条件时将剩余量变为一半或三分之一，求最少天数。

## 合并除法之前的连续单吃操作

按第一次采用的除法分类。先吃掉相应余数到达最近倍数，花一天做除法，再记忆化求处理商的代价。

## 为什么成立

若先额外单吃若干整组再除，可以把这些操作放到除法之后，每组只需再吃一个，不会更慢。故只需考虑最近倍数。各状态都是原数除以二和三的若干次幂后向下取整，数量为对数平方级。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def minDays(self, n):
        @lru_cache(None)
        def days(x):
            if x < 2:
                return x
            return 1 + min(x % 2 + days(x // 2), x % 3 + days(x // 3))

        return days(n)
```

时间为 O(log² n) 期望，辅助空间为 O(log² n)。

## 边界与验证

零个和一个直接返回。除数比当前数更大时该分支代价不会小于直接吃完。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
