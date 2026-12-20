# 959. 由斜杠划分区域

[力扣中国站原题](https://leetcode.cn/problems/regions-cut-by-slashes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求正方形网格被各单元内的斜线划分出的区域总数。

## 把边界收缩为一点，统计新增闭环

先将网格外框上的所有顶点合并，再逐条加入斜线。若斜线端点已经连通，区域数加一，否则合并两端。

## 为什么成立

斜线之间只会在端点相接。新边连接同一分量的两个点时会闭合一条回路，在平面内切出一个新区域，连接不同分量则不会增加区域。

## Python 3 实现

```python
class Solution:
    def regionsBySlashes(self, grid):
        n = len(grid)
        k = n + 1
        p = list(range(k * k))

        def find(i):
            while p[i] != i:
                p[i] = p[p[i]]
                i = p[i]
            return i

        for i in range(k):
            p[i] = p[n * k + i] = p[i * k] = p[i * k + n] = 0
        ans = 1
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                if c == " ":
                    continue
                pos = i * k + j
                if c == "/":
                    a, b = pos + 1, pos + k
                else:
                    a, b = pos, pos + k + 1
                a, b = find(a), find(b)
                if a == b:
                    ans += 1
                else:
                    p[a] = b
        return ans
```

时间为 O(n² log(n+1))，辅助空间为 O(n²)。

## 边界与验证

初始整块网格为一个区域。空格不连边，正反斜线分别对应两种对角线。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
