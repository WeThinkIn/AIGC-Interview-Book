# 1351. 统计有序矩阵中的负数

[力扣中国站原题](https://leetcode.cn/problems/count-negative-numbers-in-a-sorted-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

统计行和列均非递增的矩阵中严格小于零的元素个数。

## 从右上角跟随负数分界

记录首个负数所在列。逐行向下时从上一行的分界继续向左移动，直到左边是非负数。

## 为什么成立

列向下非递增，所以已经为负的列在下一行仍然为负。行内非递增又保证负数组成连续后缀，分界指针至多左移 n 次。

## Python 3 实现

```python
class Solution:
    def countNegatives(self, grid):
        j = len(grid[0])
        ans = 0
        for row in grid:
            while j and row[j - 1] < 0:
                j -= 1
            ans += len(row) - j
        return ans
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

零不属于负数。整行都为负时分界为零，其余行也全部为负。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
