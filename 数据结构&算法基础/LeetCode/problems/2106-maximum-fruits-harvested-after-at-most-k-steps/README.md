# 2106. 摘水果

[力扣中国站原题](https://leetcode.cn/problems/maximum-fruits-harvested-after-at-most-k-steps/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

从给定起点出发在数轴上最多走 k 步，求能采摘的最多水果。

## 按走完区间的最短路程收缩窗口

按位置递增枚举最右水果，维护当前区间的水果和。区间跨度加上起点到较近端的距离就是访问两端的最少步数，超过预算时移除最左水果。

## 为什么成立

访问两端的最短走法是先到较近端再到另一端，中间水果都会被经过。扩张区间不会降低所需步数，每处的水果数量又都为正，故对每个右端点保留最早可行左端点最优。

## Python 3 实现

```python
class Solution:
    def maxTotalFruits(self, fruits, startPos, k):
        left = total = best = 0
        for right, (x, v) in enumerate(fruits):
            total += v
            while left <= right:
                a = fruits[left][0]
                if x - a + min(abs(startPos - a), abs(startPos - x)) <= k:
                    break
                total -= fruits[left][1]
                left += 1
            best = max(best, total)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

起点可以在区间外，公式仍成立。单个水果也可能不可达，要允许窗口收缩为空。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
