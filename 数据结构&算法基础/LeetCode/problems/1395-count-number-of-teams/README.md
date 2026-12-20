# 1395. 统计作战单位数

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-teams/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按原顺序选择三名士兵，统计评分严格递增或严格递减的方案。

## 固定中间士兵并查询左侧名次前缀

评分离散化后用树状数组记录已扫描的名次。由前缀和得到左侧较小数量，配合总排名推出左右两侧较小和较大数量。

## 为什么成立

固定中间项后，递增方案数为左小乘右大，递减方案数为左大乘右小。每个合法三元组有唯一中间项，累加不会重复。

## Python 3 实现

```python
class Solution:
    def numTeams(self, rating):
        n = len(rating)
        rank = {x: i + 1 for i, x in enumerate(sorted(rating))}
        bit = [0] * (n + 1)
        ans = 0
        for i, x in enumerate(rating):
            j = rank[x]
            smaller = 0
            while j:
                smaller += bit[j]
                j -= j & -j
            j = rank[x]
            greater = i - smaller
            ans += smaller * (n - j - greater) + greater * (j - 1 - smaller)
            while j <= n:
                bit[j] += 1
                j += j & -j
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

评分互不相同，当前项尚未计入树状数组。最左和最右位置都不会产生三元组。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
