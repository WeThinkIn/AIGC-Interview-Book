# 502. IPO

[力扣中国站原题](https://leetcode.cn/problems/ipo/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/ipo/submissions/764052681/)已核对 40/40 个用例。运行时间 117 ms，击败 **91.49%**，内存 43.6 MB，击败 92.11%。 [查看同语言对比](../../官方判题.md)

最多做 k 个项目，求最终可达到的最大资金。

## 按资金解锁项目，用堆选最高利润

按资金门槛排序，资金增长时把新可行的项目加入大顶堆。每轮优先做其中利润最高的一项。若所有项目最初都可做，直接选最大的 k 项。

## 为什么成立

若某个最优计划先做更小利润的项目，可以用堆顶替换，并在原堆顶的位置补回该项目。替换后的各步资金不会更少，因此后面的项目依旧可做。

## Python 3 实现

```python
from heapq import heappush, heappop, nlargest


class Solution:
    def findMaximizedCapital(self, k, w, profits, capital):
        if max(capital) <= w:
            return w + sum(nlargest(k, profits))
        projects = sorted(zip(capital, profits))
        available = []
        pos = 0
        for _ in range(min(k, len(projects))):
            while pos < len(projects) and projects[pos][0] <= w:
                heappush(available, -projects[pos][1])
                pos += 1
            if not available or not available[0]:
                break
            w -= heappop(available)
        return w
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

门槛不用从资金里扣掉。可行项目为空或最高利润为零时，继续做也不会解锁更多项目。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
