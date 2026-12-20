# 59. 螺旋矩阵 II

[力扣中国站原题](https://leetcode.cn/problems/spiral-matrix-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/spiral-matrix-ii/submissions/764034860/)已核对 20/20 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 9.97%。 [查看同语言对比](../../官方判题.md)

从左上角出发，按顺时针螺旋顺序向方阵填入 1 到 n²。

## 每条边只写起点，终点留给下一条边

每层由最小和最大坐标确定。依次填上、右、下、左四条边，各边都不填自己的终点，最后收缩到内部方阵。

## 为什么成立

每个角只属于从该角出发的边，因此四个边段互不重叠又完整覆盖外圈。内圈重复同样的过程。

## Python 3 实现

```python
class Solution:
    def generateMatrix(self, n: int) -> list[list[int]]:
        matrix = [[0] * n for _ in range(n)]
        a, b, value = 0, n - 1, 1
        while a < b:
            for col in range(a, b):
                matrix[a][col] = value
                value += 1
            for row in range(a, b):
                matrix[row][b] = value
                value += 1
            for col in range(b, a, -1):
                matrix[b][col] = value
                value += 1
            for row in range(b, a, -1):
                matrix[row][a] = value
                value += 1
            a += 1
            b -= 1
        if a == b:
            matrix[a][a] = value
        return matrix
```

时间为 O(n²)，辅助空间为 O(1)，不含输出矩阵。

## 边界与验证

奇数阶矩阵最后还剩一个中心格。n 等于 1 时应直接填入 1。

本地通过 2 组公开输入和 20 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
