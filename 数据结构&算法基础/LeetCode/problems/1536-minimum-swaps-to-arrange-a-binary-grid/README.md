# 1536. 排布二进制网格的最少交换次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-swaps-to-arrange-a-binary-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

只交换相邻两行，求让主对角线上方全为零所需的最少交换次数。

## 逐行上移最近满足条件的候选

记录每行最靠右的一所在列。第 i 行要求这个列号不超过 i，从剩余行里提取最靠前的合格行并上移。

## 为什么成立

各行的条件从上到下只会放宽。若某个可行顺序先选较远的合格行，可以交换它与最近合格行的最终位置，较远行仍合法且逆序对数量不增。相邻交换的最小次数等于逆序对数。

## Python 3 实现

```python
class Solution:
    def minSwaps(self, grid):
        n = len(grid)
        limits = [next((j for j in range(n - 1, -1, -1) if row[j]), -1) for row in grid]
        ans = 0
        for i in range(n):
            j = i
            while j < n and limits[j] > i:
                j += 1
            if j == n:
                return -1
            ans += j - i
            limits.insert(i, limits.pop(j))
        return ans
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

全零行的最右一位置记负一。剩余部分没有合格行时无法通过交换解决。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
