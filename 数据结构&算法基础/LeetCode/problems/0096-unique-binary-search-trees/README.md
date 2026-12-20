# 96. 不同的二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/unique-binary-search-trees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/unique-binary-search-trees/submissions/764036300/)已核对 19/19 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 46.41%。 [查看同语言对比](../../官方判题.md)

求 n 个不同有序键能够构成多少种二叉搜索树。

## 用卡特兰数计算不同树形数量

令 C₀=1。根节点左侧可以有 0 到 n−1 个节点。左右形状独立，得到递推 Cₙ=Σ CᵢCₙ₋₁₋ᵢ，直接使用对应的卡特兰数公式。

## 为什么成立

把递推写成生成函数 C(x)=1+xC(x)²。选择常数项为 1 的根，展开 (1−√(1−4x))/(2x)，第 n 项系数为 C(2n,n)/(n+1)，正好是所求数量。

## Python 3 实现

```python
from math import comb


class Solution:
    def numTrees(self, n: int) -> int:
        return comb(2 * n, n) // (n + 1)
```

时间为 O(n) 次乘除的上界，辅助空间为 O(1) 个计数变量。

## 边界与验证

空子树贡献一种形状。使用整数整除，避免浮点计算带来的舍入误差。复杂度按题设范围的整数运算估计。

本地通过 2 组公开输入和 19 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 二叉搜索树 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
