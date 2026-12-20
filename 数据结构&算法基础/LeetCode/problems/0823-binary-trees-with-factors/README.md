# 823. 带因子的二叉树

[力扣中国站原题](https://leetcode.cn/problems/binary-trees-with-factors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

统计节点值来自给定数组、每个非叶子节点等于两个孩子乘积的二叉树数量。

## 按根值从小到大组合左右子树

每个数初始可以单独作为叶子。枚举不超过平方根的左因子，检查对应商是否已经有方案，再把左右子树的方案数相乘。

## 为什么成立

所有元素大于一，真因子一定先于根被处理。给定左右根值，子树可以独立选择。不同因子可以交换左右，因子相同时乘法本身已经枚举全部有序子树对。

## Python 3 实现

```python
class Solution:
    def numFactoredBinaryTrees(self, arr):
        mod = 10**9 + 7
        dp = {}
        values = sorted(arr)
        for x in values:
            ways = 1
            for a in values:
                if a * a > x:
                    break
                b, r = divmod(x, a)
                if not r and b in dp:
                    ways += dp[a] * dp[b] * (1 if a == b else 2)
            dp[x] = ways % mod
        return sum(dp.values()) % mod
```

时间为 O(n²) 最坏，辅助空间为 O(n)。

## 边界与验证

数组只限制可使用的数值，每个值可以多次使用。最终累加不同根的方案数并取模。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
