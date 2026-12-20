# 1691. 堆叠长方体的最大高度

[力扣中国站原题](https://leetcode.cn/problems/maximum-height-by-stacking-cuboids/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

允许旋转长方体，按三维分别不超过下层的要求堆叠，求最大总高度。

## 统一三边次序后求最大高度链

把每个长方体三边升序排列，最长边作为高度。再把所有长方体按边长三元组排序，依次计算以当前长方体为底的最大高度。

## 为什么成立

若两组边长能逐维配对满足大小关系，将它们各自排序后仍逐维满足。因此整堆可统一将最长边放在竖直方向而不失去可堆性，且高度不会变小。排序后第一维已有序，只需再比较另外两维。

## Python 3 实现

```python
class Solution:
    def maxHeight(self, cuboids):
        a = sorted(sorted(box) for box in cuboids)
        dp = []
        for i, (x, y, z) in enumerate(a):
            above = 0
            for j in range(i):
                if a[j][1] <= y and a[j][2] <= z and dp[j] > above:
                    above = dp[j]
            dp.append(above + z)
        return max(dp)
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

边长相等允许叠放。同样尺寸的多个长方体是独立个体，都可以使用。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
