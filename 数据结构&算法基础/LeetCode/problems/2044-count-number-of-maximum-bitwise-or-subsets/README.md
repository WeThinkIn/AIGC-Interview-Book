# 2044. 统计按位或能得到最大值的子集数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-maximum-bitwise-or-subsets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

统计按位或等于全数组可达最大值的非空下标子集数量。

## 按位或达到总掩码时直接计入所有后续选择

全部元素按位或得到目标。递归枚举每项取与不取，一旦当前值等于目标就把剩余每项的两种选择一次计入。

## 为什么成立

加入元素只会增加已置位的集合，不可能超过全部元素的并集。因此一旦已包含全部可置位，所有后续选择都合法，分支数为二的剩余项数次幂。

## Python 3 实现

```python
from functools import reduce
from operator import or_


class Solution:
    def countMaxOrSubsets(self, nums):
        goal = reduce(or_, nums)
        n = len(nums)

        def dfs(i, v):
            if v == goal:
                return 1 << (n - i)
            if i == n:
                return 0
            return dfs(i + 1, v | nums[i]) + dfs(i + 1, v)

        return dfs(0, 0)
```

时间为 O(2^n) 最坏，辅助空间为 O(n)。

## 边界与验证

数组只含正整数，目标非零，所以空集不会误计。重复元素必须按下标独立选择。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
