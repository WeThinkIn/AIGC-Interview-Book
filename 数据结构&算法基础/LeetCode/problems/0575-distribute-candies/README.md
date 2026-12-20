# 575. 分糖果

[力扣中国站原题](https://leetcode.cn/problems/distribute-candies/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/distribute-candies/submissions/764148368/)已核对 206/206 个用例。运行时间 26 ms，击败 **45.35%**，内存 20.9 MB，击败 58.14%。 [查看同语言对比](../../官方判题.md)

从偶数颗糖中选一半，求最多有多少种口味。

## 同时考虑可选数量与种类上限

计算不同种类总数，与允许选择的颗数取较小值。

## 为什么成立

每种先取一颗就能达到两个上限中的较小者。若种类不足，再从已有种类补足颗数，种类总数不会减少。

## Python 3 实现

```python
class Solution:
    def distributeCandies(self, candyType):
        return min(len(candyType) // 2, len(set(candyType)))
```

时间为 O(n) 期望，辅助空间为 O(d)，d 为糖果种类数。

## 边界与验证

重复次数不影响能否取到该种类的第一颗糖。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
