# 2028. 找出缺失的观测数据

[力扣中国站原题](https://leetcode.cn/problems/find-missing-observations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

已知若干次掷骰子的点数、缺少的记录数和总体平均值，恢复任意一组合法的缺失点数。

## 从总点数中扣除已知部分，再平均分配

用平均值乘总次数得到完整总和，减去已知记录。检查剩余总和是否在 n 到 6n 之间，然后把商分给每个位置，再给前余数个位置各加一。

## 为什么成立

若总和越界，每个点数都在一到六之间的约束不可能满足。若在范围内，平均分配产生的两个相邻整数都在合法范围，且总和恰好为所求。m 是已知记录数。

## Python 3 实现

```python
class Solution:
    def missingRolls(self, rolls, mean, n):
        total = mean * (len(rolls) + n) - sum(rolls)
        if not n <= total <= 6 * n:
            return []
        q, r = divmod(total, n)
        return [q + 1] * r + [q] * (n - r)
```

时间为 O(m+n)，辅助空间为 O(n) 拼接缓冲。

## 边界与验证

总和为 6n 时余数一定为零，不会生成七。无解返回空列表。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
