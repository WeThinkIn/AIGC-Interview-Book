# 1561. 你可以获得的最大硬币数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-coins-you-can-get/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每轮拿出三堆硬币，第一人取最大堆，自己取次大堆，求自己的最大总数。

## 把最小三分之一留给第三人

升序排序后把最小三分之一的堆留给第三人。剩余部分从大到小两两选取，自己拿每对较小的那堆。

## 为什么成立

若自己第 i 大的收获为 x，则至少有 2i 堆不少于 x，因为每轮还要给第一人一堆不小于自己所得的硬币。配对方案在每一项都达到这个上界。

## Python 3 实现

```python
class Solution:
    def maxCoins(self, piles):
        piles.sort()
        return sum(piles[i] for i in range(len(piles) // 3, len(piles), 2))
```

时间为 O(n log n)，辅助空间为 O(n)，由排序使用。

## 边界与验证

相等大小的堆也属于不同位置。总堆数保证是三的倍数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
