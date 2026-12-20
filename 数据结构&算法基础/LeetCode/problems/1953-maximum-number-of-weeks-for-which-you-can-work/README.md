# 1953. 你可以工作的最大周数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-weeks-for-which-you-can-work/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每周完成一个阶段任务，连续两周不能属于同一项目，求最多可持续工作的周数。

## 统计其他项目能隔开的最多任务数

设任务最多的项目以外共有 r 个任务。它们至多把最大项目分隔成 r+1 次，因此总周数不超过 2r+1，也不能超过全部任务数。

## 为什么成立

若最大项目超过 r+1，交替安排它与其余项目可得到 2r+1 周。否则任一项目任务数都不超过总数的一半向上取整，按频次从高到低先排奇数周再排偶数周，就能避免相邻重复并用完任务。

## Python 3 实现

```python
class Solution:
    def numberOfWeeks(self, milestones):
        total = sum(milestones)
        other = total - max(milestones)
        return min(total, 2 * other + 1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只有一个项目时只能工作一周。总数可超过三十二位整数范围。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
