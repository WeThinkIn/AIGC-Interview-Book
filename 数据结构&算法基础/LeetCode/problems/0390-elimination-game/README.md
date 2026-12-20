# 390. 消除游戏

[力扣中国站原题](https://leetcode.cn/problems/elimination-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/elimination-game/submissions/764047214/)已核对 3377/3377 个用例。运行时间 3 ms，击败 **72.16%**，内存 19 MB，击败 92.78%。 [查看同语言对比](../../官方判题.md)

从一到 n 开始，交替从左右端每隔一个删除一个，求最后剩下的数。

## 跟踪等差序列首项与间距

用首项、公差、元素个数和当前方向描述剩余序列。每轮数量减半、公差加倍，若从左开始或当前数量为奇数，首项向右移动一个原公差。

## 为什么成立

保留下来的数总是原序列中每隔两项的一组。左删时首项必被删除，右删时只有奇数长度会删到首项，因此四个量足以更新整轮。

## Python 3 实现

```python
class Solution:
    def lastRemaining(self, n):
        head = step = 1
        left = True
        while n > 1:
            if left or n & 1:
                head += step
            n //= 2
            step *= 2
            left = not left
        return head
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

首项的推进量使用更新前的公差。输入只有一个元素时不做任何删除。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
