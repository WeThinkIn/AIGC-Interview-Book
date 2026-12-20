# 63. 不同路径 II

[力扣中国站原题](https://leetcode.cn/problems/unique-paths-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/unique-paths-ii/submissions/764035049/)已核对 43/43 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 26.14%。 [查看同语言对比](../../官方判题.md)

只能向右或向下移动，求绕开障碍从左上角走到右下角的路径数量。

## 障碍格清零，其余格合并上方和左侧路径

用一行数组保存路径数。更新前的同一列表示上方格子，刚写入的前一列表示左侧格子。遇到障碍就把该列清零。

## 为什么成立

到达正常格子的路径按最后一步来自上方或左侧分成不相交的两类。障碍格没有任何路径能经过，所以其贡献必须清空。

## Python 3 实现

```python
class Solution:
    def uniquePathsWithObstacles(self, obstacleGrid: list[list[int]]) -> int:
        if obstacleGrid[0][0] or obstacleGrid[-1][-1]:
            return 0
        n = len(obstacleGrid[0])
        ways = [0] * (n + 1)
        ways[1] = 1
        for row in obstacleGrid:
            for j, wall in enumerate(row, 1):
                if wall:
                    ways[j] = 0
                else:
                    ways[j] += ways[j - 1]
        return ways[n]
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

起点或终点有障碍时答案为 0。第一行遇到障碍后，障碍右侧的格子没有从上方绕行的路径。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
