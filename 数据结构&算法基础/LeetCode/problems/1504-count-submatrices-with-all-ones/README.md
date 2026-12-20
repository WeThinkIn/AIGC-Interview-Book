# 1504. 统计全 1 子矩形

[力扣中国站原题](https://leetcode.cn/problems/count-submatrices-with-all-ones/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计矩阵中全部元素都为一的非空子矩形。

## 按右下角累计所有后缀的最小高度

逐行维护每列连续一的高度。固定右端点后，不同左端点对应的可选高度数就是区间最小高度。用单调栈按相同最小值分组并维护加权总和。

## 为什么成立

新高度会把此前不低于它的所有最小值压到当前高度，因此可弹栈合并，并加上新出现的单列区间。每个矩形由右下角、左端和高度唯一确定。

## Python 3 实现

```python
class Solution:
    def numSubmat(self, mat):
        h = [0] * len(mat[0])
        ans = 0
        for row in mat:
            stack = []
            total = 0
            for j, x in enumerate(row):
                h[j] = h[j] + 1 if x else 0
                height = h[j]
                width = 1
                while stack and stack[-1][0] >= height:
                    old, count = stack.pop()
                    width += count
                    total -= old * count
                total += width * height
                stack.append((height, width))
                ans += total
        return ans
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

遇到零时本列高度清零，所有经过零并以当前格结尾的矩形贡献都为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
