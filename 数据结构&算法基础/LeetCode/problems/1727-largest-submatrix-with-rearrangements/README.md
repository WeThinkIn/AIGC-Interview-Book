# 1727. 重新排列后的最大子矩阵

[力扣中国站原题](https://leetcode.cn/problems/largest-submatrix-with-rearrangements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

可重新排列矩阵的列，求全为一的子矩形最大面积。

## 延续上一行的列高顺序

保存上一行非零列按连续一的高度降序排列的下标。仍为一的列高度同时加一，新出现的列高为一，依次追加到末尾。枚举每个宽度并计算面积。

## 为什么成立

对固定底边和宽度，选最高的若干列能使最短列尽量高，这些列可一次重排到一起。旧列等量增高保持相对顺序，所有新列排在末尾即可，无需重新排序。

## Python 3 实现

```python
class Solution:
    def largestSubmatrix(self, matrix):
        heights = [0] * len(matrix[0])
        order = []
        ans = 0
        for row in matrix:
            nxt = []
            for j in order:
                if row[j]:
                    heights[j] += 1
                    nxt.append(j)
                    ans = max(ans, len(nxt) * heights[j])
            for j, x in enumerate(row):
                if not x:
                    heights[j] = 0
                elif not heights[j]:
                    heights[j] = 1
                    nxt.append(j)
            ans = max(ans, len(nxt))
            order = nxt
        return ans
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

遇零的列须清空高度。只使用高为一的列时，最大宽度就是当前行一的总数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
