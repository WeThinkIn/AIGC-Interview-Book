# 216. 组合总和 III

[力扣中国站原题](https://leetcode.cn/problems/combination-sum-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/combination-sum-iii/submissions/764042401/)已核对 19/19 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 54.80%。 [查看同语言对比](../../官方判题.md)

从一到九中选出 k 个互异正整数，找出和为 n 的所有组合。

## 枚举固定长度的递增组合

按递增下标依次生成 k 元组，计算总和，只将命中目标的元组转成列表。

## 为什么成立

每个合法集合都有唯一的严格递增排列，组合枚举恰好生成一次这种排列。总和筛选保留所有且仅有符合条件的结果。

## Python 3 实现

```python
from itertools import combinations


class Solution:
    def combinationSum3(self, k, n):
        return [list(c) for c in combinations(range(1, 10), k) if sum(c) == n]
```

时间为 O(k · C(9,k))，辅助空间为 O(k)，不计答案。

## 边界与验证

候选数字总共九个，中间组合至多 126 种。即使目标不在可行区间，结果也自然为空。

本地通过 3 组公开输入和 480 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
