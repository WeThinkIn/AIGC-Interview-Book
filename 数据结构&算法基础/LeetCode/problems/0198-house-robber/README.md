# 198. 打家劫舍

[中国站原题](https://leetcode.cn/problems/house-robber/) · 动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/house-robber/submissions/764030441/)已核对 70/70 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 87.11%。 [查看同语言对比](../../官方判题.md)

从一排房屋中选取若干互不相邻的位置，使金额总和最大。

## 跳过当前房屋或隔一间接上收益

维护处理到前一间、前两间房屋时各自能获得的最高金额。遇到当前金额 x，比较不取当前房屋的旧答案和取当前房屋时的隔位答案加 x。

## 为什么成立

任意可行方案必然属于取当前房屋或不取这两类。取时前一间被排除，前面的部分可以独立最优。不取时直接沿用前一段最优值。两者取大即可。

## Python 3

```python
class Solution:
    def rob(self, nums):
        older = prev = 0
        for value in nums:
            older, prev = prev, max(prev, older + value)
        return prev
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

不能简单比较所有奇数位与偶数位的和。例如 [2,1,1,2] 同时选两端得到 4，高于两组奇偶位和。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 杨辉三角](../0118-pascals-triangle/README.md) · [下一题 · 完全平方数](../0279-perfect-squares/README.md)
