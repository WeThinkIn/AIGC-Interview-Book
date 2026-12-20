# 417. 太平洋大西洋水流问题

[力扣中国站原题](https://leetcode.cn/problems/pacific-atlantic-water-flow/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/pacific-atlantic-water-flow/submissions/764048654/)已核对 114/114 个用例。运行时间 22 ms，击败 **90.02%**，内存 20.3 MB，击败 95.51%。 [查看同语言对比](../../官方判题.md)

找出水能沿不升高的路径流向两片海洋的所有格子。

## 从两组海岸逆着水流搜索

分别以左上两条边和右下两条边为起点，沿高度不低于当前格的邻居反向搜索，最后求两个可达集合的交集。

## 为什么成立

任意向低处或等高处流动的路径反过来都会满足高度不下降。故每次搜索得到的正好是能流到对应海洋的格子。

## Python 3 实现

```python
class Solution:
    def pacificAtlantic(self, heights):
        m, n = len(heights), len(heights[0])

        def reach(stack):
            seen = set(stack)
            while stack:
                i, j = stack.pop()
                for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if (
                        0 <= x < m
                        and 0 <= y < n
                        and (x, y) not in seen
                        and heights[x][y] >= heights[i][j]
                    ):
                        seen.add((x, y))
                        stack.append((x, y))
            return seen

        a = reach([(0, j) for j in range(n)] + [(i, 0) for i in range(1, m)])
        b = reach([(m - 1, j) for j in range(n)] + [(i, n - 1) for i in range(m - 1)])
        return [[x, y] for x, y in a & b]
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

等高平台可以互通，需要在入栈时去重。单行或单列也可能同时靠近两片海洋。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
