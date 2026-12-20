# 1901. 寻找峰值 II

[力扣中国站原题](https://leetcode.cn/problems/find-a-peak-element-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

矩阵中相邻元素不同，找出严格大于上下左右邻居的任意位置。

## 用中间行的最大值判断峰值所在半区

固定中间行的一个最大元素，比较它与正下方元素。若下方更大，保留下半区，否则保留包括中间行的上半区。最后在剩余行取最大值。

## 为什么成立

下移下界时，新下界行最大值大于其上一行所有数。上移上界时，选定的行最大值严格大于正下方邻居。两界相遇时，同一选法得到的行最大值上下均不被压过，左右又因相邻互异而更小。

## Python 3 实现

```python
class Solution:
    def findPeakGrid(self, mat):
        lo, hi = 0, len(mat) - 1
        while lo < hi:
            i = (lo + hi) // 2
            row = mat[i]
            j = row.index(max(row))
            if mat[i + 1][j] > row[j]:
                lo = i + 1
            else:
                hi = i
        return [lo, mat[lo].index(max(mat[lo]))]
```

时间为 O(n log(m+1))，辅助空间为 O(1)。

## 边界与验证

并列的行最大值始终用最左边一个，保证上界处选择一致。单行时直接找行最大值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
