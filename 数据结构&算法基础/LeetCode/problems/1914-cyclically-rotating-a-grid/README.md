# 1914. 循环轮转矩阵

[力扣中国站原题](https://leetcode.cn/problems/cyclically-rotating-a-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

将偶数行列矩阵的每一圈独立逆时针旋转 k 步。

## 把每一圈按逆时针展开并做循环下标映射

从各圈左上角沿左、下、右、上四边列出一圈坐标。保存原有值，再按当前编号减 k 对周长取余读取应放到这里的值。

## 为什么成立

坐标按旋转方向排列，一步操作就把每项沿列表前移一个编号。旋转 k 步后当前编号的来源恰是往回数 k 个位置，取余自然处理多圈旋转。

## Python 3 实现

```python
class Solution:
    def rotateGrid(self, grid, k):
        m, n = len(grid), len(grid[0])
        for t in range(min(m, n) // 2):
            b, r = m - 1 - t, n - 1 - t
            edge = [(i, t) for i in range(t, b)]
            edge += [(b, j) for j in range(t, r)]
            edge += [(i, r) for i in range(b, t, -1)]
            edge += [(t, j) for j in range(r, t, -1)]
            vals = [grid[i][j] for i, j in edge]
            for q, (i, j) in enumerate(edge):
                grid[i][j] = vals[(q - k) % len(edge)]
        return grid
```

时间为 O(mn)，辅助空间为 O(m+n)，原地修改矩阵。

## 边界与验证

各边只包含起点，避免重复角点。最内层只有两行或两列时同样适用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
