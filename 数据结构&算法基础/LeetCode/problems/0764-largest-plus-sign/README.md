# 764. 最大加号标志

[力扣中国站原题](https://leetcode.cn/problems/largest-plus-sign/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

在含禁用格的方阵中找阶数最大的轴对齐加号。

## 四个方向累积连续可用长度

分别按行左右、按列上下扫描，连续可用格数遇到禁用格就归零。每个中心只保存四个方向到目前为止的最小连续长度。

## 为什么成立

阶数为 k 的加号需要每个方向连同中心至少有 k 个连续可用格。最短的一臂限制阶数，四向最小值也能实际形成该大小的加号。

## Python 3 实现

```python
class Solution:
    def orderOfLargestPlusSign(self, n, mines):
        blocked = {i * n + j for i, j in mines}
        order = [[n] * n for _ in range(n)]
        for i in range(n):
            left = right = up = down = 0
            for j in range(n):
                t = n - 1 - j
                left = 0 if i * n + j in blocked else left + 1
                right = 0 if i * n + t in blocked else right + 1
                up = 0 if j * n + i in blocked else up + 1
                down = 0 if t * n + i in blocked else down + 1
                order[i][j] = min(order[i][j], left)
                order[i][t] = min(order[i][t], right)
                order[j][i] = min(order[j][i], up)
                order[t][i] = min(order[t][i], down)
        return max(map(max, order))
```

时间为 O(n²) 期望，辅助空间为 O(n²)。

## 边界与验证

四个方向都包含中心，不额外加一。全是禁用格时最大阶数为零。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
