# 1424. 对角线遍历 II

[力扣中国站原题](https://leetcode.cn/problems/diagonal-traverse-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

把各行长度不同的二维列表按左下到右上的对角顺序输出。

## 按行列和分组并组内反转

逐行将元素加入编号为行号加列号的列表。按编号递增访问各组，每组倒序输出。

## 为什么成立

同一条目标对角线上的行列和相同。扫描顺序使组内行号递增，逆序取出便是从大行号向小行号的要求。

## Python 3 实现

```python
class Solution:
    def findDiagonalOrder(self, nums):
        diagonals = []
        for i, row in enumerate(nums):
            for j, x in enumerate(row):
                if i + j == len(diagonals):
                    diagonals.append([])
                diagonals[i + j].append(x)
        return [x for group in diagonals for x in reversed(group)]
```

时间为 O(N)，N 为所有行的元素总数，辅助空间为 O(N)。

## 边界与验证

每行至少一个元素，首次遇到的新编号只会比已有最大编号多一，无须补齐缺失列。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
