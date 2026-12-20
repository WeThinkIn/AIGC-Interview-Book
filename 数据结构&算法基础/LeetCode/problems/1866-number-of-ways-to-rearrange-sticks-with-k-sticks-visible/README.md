# 1866. 恰有 K 根木棍可以看到的排列数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-rearrange-sticks-with-k-sticks-visible/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

将高度各不相同的 n 根木棍排列成一行，求从左边恰能看到 k 根的排列数。

## 插入最短木棍并按可见根数递推

给定较高的 n−1 根木棍的排列，把最短的木棍插入。放在最前面时可见数加一，其余 n−1 个位置不会改变可见数量。

## 为什么成立

最短木棍不会遮住任何原来的木棍，且在前面有其他木棍时完全不可见。删掉最短木棍能唯一还原原排列和插入位置，因此两类计数互斥且完备。

## Python 3 实现

```python
class Solution:
    def rearrangeSticks(self, n, k):
        dp = [1] + [0] * k
        for size in range(1, n + 1):
            for visible in range(min(k, size), 0, -1):
                dp[visible] = (dp[visible - 1] + (size - 1) * dp[visible]) % 1000000007
            dp[0] = 0
        return dp[k]
```

时间为 O(nk)，辅助空间为 O(k)。

## 边界与验证

空排列有一种且可见零根。滚动数组按可见数倒序更新，防止使用本轮的状态。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
