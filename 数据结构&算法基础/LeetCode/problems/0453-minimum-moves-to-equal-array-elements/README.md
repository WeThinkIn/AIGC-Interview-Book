# 453. 最小操作次数使数组元素相等

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements/submissions/764050224/)已核对 87/87 个用例。运行时间 6 ms，击败 **48.35%**，内存 20.5 MB，击败 16.10%。 [查看同语言对比](../../官方判题.md)

每次让除一个元素之外的所有元素加一，求让数组相等的最少次数。

## 每次操作等价于单独减一

同时给全体元素减一不会改变元素之间的差距，所以每步可以看成只将被排除的那个值减一。把所有元素减到原最小值即可。

## 为什么成立

仅允许减一时，最终公共值不可能高于原最小值。公共值越低总操作越多，故取原最小值达到下界，次数为每个数超出的总和。

## Python 3 实现

```python
class Solution:
    def minMoves(self, nums):
        return sum(nums) - len(nums) * min(nums)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

允许负数。所有元素本来就相等时无需操作。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
