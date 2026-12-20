# 950. 按递增顺序显示卡牌

[力扣中国站原题](https://leetcode.cn/problems/reveal-cards-in-increasing-order/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求一副牌的初始顺序，使反复展示顶牌并把下一张挪到底部时，展示值严格递增。

## 逆向还原每次展示与移牌操作

从最大值向最小值恢复。先把牌尾移回牌首，再把刚才展示的牌放到最前面。

## 为什么成立

正向操作先移除顶牌再向左轮转，逆操作必须先向右轮转再恢复顶牌。每一步都唯一还原前一个牌堆。

## Python 3 实现

```python
from collections import deque


class Solution:
    def deckRevealedIncreasing(self, deck):
        q = deque()
        for x in sorted(deck, reverse=True):
            q.rotate(1)
            q.appendleft(x)
        return list(q)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

空牌堆和单牌堆的轮转不会改变顺序。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 排序 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
