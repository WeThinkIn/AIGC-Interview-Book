# 740. 删除并获得点数

[力扣中国站原题](https://leetcode.cn/problems/delete-and-earn/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/delete-and-earn/submissions/764156046/)已核对 52/52 个用例。运行时间 4 ms，击败 **68.77%**，内存 20.4 MB，击败 58.63%。 [查看同语言对比](../../官方判题.md)

选取数值获得点数并删除相邻值，求最大总分。

## 按数值聚合得分后做相邻互斥选择

每个值的全部出现合为一笔得分。维护跳过和选择当前数的两种收益，只有当前值与前一值相邻时才强制从上次跳过状态转入。

## 为什么成立

选择某个值会一次性排除它两侧的值，同值剩余项再选不增加限制。故最优方案中同一值可以全部选择，且冲突只发生在排序后相差一的两个值之间。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def deleteAndEarn(self, nums):
        freq = Counter(nums)
        skip = take = 0
        last = -1
        for x in sorted(freq):
            best = max(skip, take)
            take = x * freq[x] + (skip if x == last + 1 else best)
            skip = best
            last = x
        return max(skip, take)
```

时间为 O(n+d log d)，d 为不同值个数，辅助空间为 O(d)。

## 边界与验证

相邻的两个不同值可能相差很大，不能把排序后的所有相邻项都视为互斥。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
