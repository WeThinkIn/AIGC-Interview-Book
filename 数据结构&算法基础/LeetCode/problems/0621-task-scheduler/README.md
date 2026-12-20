# 621. 任务调度器

[力扣中国站原题](https://leetcode.cn/problems/task-scheduler/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/task-scheduler/submissions/764149659/)已核对 73/73 个用例。运行时间 18 ms，击败 **70.59%**，内存 20.7 MB，击败 12.54%。 [查看同语言对比](../../官方判题.md)

在相同任务之间至少间隔 n 个时间单位时，求完成所有任务的最短时长。

## 按最高频任务划分冷却区间

统计最大频次和达到它的任务数。前面每一轮预留冷却间隔，最后一轮仅保留并列最高频的任务，再与总任务数取最大值。

## 为什么成立

出现 f 次的任务最早在第 1+(f−1)(n+1) 个时刻完成，多种同频任务的末次执行还需各占一个位置。按频次从高到低把其他任务摊入前 f−1 轮，每种在一轮内至多出现一次。空位不足时轮次被填长，冷却条件依然成立，总任务数就成为限制。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def leastInterval(self, tasks, n):
        freq = Counter(tasks)
        high = max(freq.values())
        tied = sum(v == high for v in freq.values())
        return max(len(tasks), (high - 1) * (n + 1) + tied)
```

时间为 O(m)，m 为任务总数，辅助空间为 O(1)，只有 26 个任务名。

## 边界与验证

并列最高频的任务都要计入末轮。冷却时间为零时答案等于任务总数。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
