# 2350. 不可能得到的最短骰子序列

[力扣中国站原题](https://leetcode.cn/problems/shortest-impossible-sequence-of-rolls/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从投掷记录中按顺序选数字，求最短的无法选出的骰子点数序列长度。

## 每收齐一套点数就切出一个最短完整段

从左到右收集本段出现的点数，刚好集齐全部 k 种就切段并清空记录，返回完整段数加一。

## 为什么成立

若得到 t 段，每段各选一个就能组成任意长度 t 的序列。把各段最后才补齐的点数按段串联，按最早匹配也只能恰好到各段结尾。再追加尾段缺少的一个点数就无法匹配，所以下界可达。

## Python 3 实现

```python
class Solution:
    def shortestSequence(self, rolls, k):
        seen = set()
        length = 1
        for x in rolls:
            seen.add(x)
            if len(seen) == k:
                seen.clear()
                length += 1
        return length
```

时间为 O(n)，辅助空间为 O(k)。

## 边界与验证

末尾没有剩余记录时，任意点数都可作为缺失点。若从未集齐，缺少的单个点数就是答案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
