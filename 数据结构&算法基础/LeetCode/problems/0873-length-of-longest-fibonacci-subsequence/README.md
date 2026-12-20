# 873. 最长的斐波那契子序列的长度

[力扣中国站原题](https://leetcode.cn/problems/length-of-longest-fibonacci-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

在严格递增的正整数数组中寻找最长的斐波那契式子序列，长度不足三时返回零。

## 只从无法向前延伸的数对启动数列

建立数值集合。枚举起始数对 a、b，若 b−a 在数组中并且严格小于 a，就能把它向前延伸，因此跳过。对其他数对不断查找两项之和。

## 为什么成立

把相邻两项看成一个状态。每个状态的前驱和后继都至多一个，且数值严格递增，不会有环。所有状态分解为互不交叠的链，只从链头出发，每个数对最多被推进一次。

## Python 3 实现

```python
class Solution:
    def lenLongestFibSubseq(self, arr):
        present = set(arr)
        best = 0
        for i, a in enumerate(arr):
            for j in range(i + 1, len(arr)):
                b = arr[j]
                if b - a < a and b - a in present:
                    continue
                x, y, length = a, b, 2
                while x + y in present:
                    x, y = y, x + y
                    length += 1
                if length > best:
                    best = length
        return best if best >= 3 else 0
```

时间为 期望 O(n²)，辅助空间为 O(n)。

## 边界与验证

当前两数满足 b=2a 时前驱值等于 a，不能使用同一下标两次。应检查严格小于。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
