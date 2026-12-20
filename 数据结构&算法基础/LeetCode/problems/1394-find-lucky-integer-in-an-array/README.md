# 1394. 找出数组中的幸运数

[力扣中国站原题](https://leetcode.cn/problems/find-lucky-integer-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

返回数值等于其出现次数的最大整数。

## 统计频次并筛选值等于次数的项

先完成全部计数，再对频次等于键值的项取最大。

## 为什么成立

计数表中每个键只出现一次，且对应完整数组中的最终频次。逐键判断后取最大覆盖所有可能答案。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findLucky(self, arr):
        return max((x for x, k in Counter(arr).items() if x == k), default=-1)
```

时间为 O(n) 期望，辅助空间为 O(u)，u 为不同值个数。

## 边界与验证

没有满足条件的值时返回负一，不能在统计中途提前判定。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
