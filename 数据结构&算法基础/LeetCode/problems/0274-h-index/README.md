# 274. H 指数

[力扣中国站原题](https://leetcode.cn/problems/h-index/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/h-index/submissions/764043510/)已核对 83/83 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 39.84%。 [查看同语言对比](../../官方判题.md)

给定各篇论文的引用数，求至少有 h 篇论文各被引用不少于 h 次的最大 h。

## 按引用数分桶并累计后缀频数

引用次数超过论文总数时统一放到最后一桶。从大到小扫描桶，累加引用数不低于当前候选值的论文数。

## 为什么成立

h 不会超过论文总数，所以将更高引用数合并不会改变任意候选值的判定。降序搜索第一次满足条件的值正是最大可行值。

## Python 3 实现

```python
class Solution:
    def hIndex(self, citations):
        n = len(citations)
        counts = [0] * (n + 1)
        for c in citations:
            counts[min(c, n)] += 1
        papers = 0
        for h in range(n, 0, -1):
            papers += counts[h]
            if papers >= h:
                return h
        return 0
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

若没有论文被引用，所有正候选都不满足，返回零。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 计数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
