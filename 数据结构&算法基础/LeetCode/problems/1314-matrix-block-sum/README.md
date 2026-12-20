# 1314. 矩阵区域和

[力扣中国站原题](https://leetcode.cn/problems/matrix-block-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

求每个位置周围行列距离均不超过 k 的所有格子之和。

## 二维前缀和查询裁剪后的矩形

用行内累加值和上方同列前缀建立二维前缀和，再把每个窗口截到合法范围。

## 为什么成立

右下前缀减去上方和左侧两部分后，左上交叠区域被多减一次，补回即可得到所需矩形。

## Python 3 实现

```python
class Solution:
    def matrixBlockSum(self, mat, k):
        m, n = len(mat), len(mat[0])
        p = [[0] * (n + 1) for _ in range(m + 1)]
        for i, r in enumerate(mat, 1):
            total = 0
            for j, x in enumerate(r, 1):
                total += x
                p[i][j] = p[i - 1][j] + total
        bounds = [(max(0, j - k), min(n, j + k + 1)) for j in range(n)]
        out = []
        for i in range(m):
            a, b = p[max(0, i - k)], p[min(m, i + k + 1)]
            out.append([b[r] - b[l] - a[r] + a[l] for l, r in bounds])
        return out
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

补一行和一列零。下边界与右边界按开区间处理，k 很大时窗口覆盖整张矩阵。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
