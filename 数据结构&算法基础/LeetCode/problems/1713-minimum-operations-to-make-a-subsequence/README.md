# 1713. 得到子序列的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-a-subsequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

允许向给定数组任意位置插入元素，求使 target 成为它的子序列所需的最少插入数。

## 把目标值映射到下标后求最长递增子序列

目标值互异，先把原数组中属于目标的元素映射到目标下标。使用二分维护各长度严格递增子序列的最小末项。

## 为什么成立

公共子序列对应映射后严格递增的下标序列，反向也成立。最大复用量就是该序列的最长长度，其他目标项均需插入且可按目标顺序补齐。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def minOperations(self, target, arr):
        where = {x: i for i, x in enumerate(target)}
        tails = []
        for x in arr:
            i = where.get(x)
            if i is None:
                continue
            j = bisect_left(tails, i)
            if j == len(tails):
                tails.append(i)
            else:
                tails[j] = i
        return len(target) - len(tails)
```

时间为 O(m+n log(m+1))，m 为目标长度，辅助空间为 O(m)。

## 边界与验证

原数组可含同值的多个副本，必须采用严格递增以防同一目标位置被复用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
