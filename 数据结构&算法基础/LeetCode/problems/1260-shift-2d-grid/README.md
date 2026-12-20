# 1260. 二维网格迁移

[力扣中国站原题](https://leetcode.cn/problems/shift-2d-grid/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

依次将格子向右移动，行尾进入下一行，末格回到首格，求操作 k 次后的矩阵。

## 将网格迁移转成行优先编号的循环平移

把每个位置转为行优先的一维编号，加上总位移后对格子数取模，再用整除和余数确定新行列。

## 为什么成立

单次迁移对应编号循环加一，连续 k 步等价于一次加 k。模加法是双射，不会发生位置冲突。

## Python 3 实现

```python
class Solution:
    def shiftGrid(self, grid, k):
        m, n = len(grid), len(grid[0])
        ans = [[0] * n for _ in range(m)]
        k %= m * n
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                p = (i * n + j + k) % (m * n)
                ans[p // n][p % n] = x
        return ans
```

时间为 O(mn)，辅助空间为 O(1)，不含输出。

## 边界与验证

移动完整的若干圈后矩阵不变。对任意矩形都用列数计算行优先编号。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
