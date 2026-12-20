# 1962. 移除石子使总数最小

[力扣中国站原题](https://leetcode.cn/problems/remove-stones-to-minimize-the-total/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每次从任一堆移除向下取整的一半石子，求执行 k 次后剩余总数的最小值。

## 按堆大小降序批量移除一半石子

按堆大小统计频次，从最大桶开始，批量执行能用的操作，把剩余石子对应的堆数放回较小桶。累计从总数中扣除实际移走的石子。

## 为什么成立

对同一堆连续处理时可移走的数量不增。各堆当前收益正比于堆大小向下取整的一半，因此总能选最大堆得到当前最大收益，降序处理各桶等价于逐次取最大值。

## Python 3 实现

```python
class Solution:
    def minStoneSum(self, piles, k):
        u = max(piles)
        freq = [0] * (u + 1)
        for x in piles:
            freq[x] += 1
        total = sum(piles)
        for x in range(u, 1, -1):
            take = min(k, freq[x])
            total -= take * (x // 2)
            freq[(x + 1) // 2] += take
            k -= take
            if not k:
                break
        return total
```

时间为 O(n+U)，U 为最大初始石子数，辅助空间为 O(U)。

## 边界与验证

只剩大小一的堆时继续操作收益为零。奇数堆剩下的是上取整的一半。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
