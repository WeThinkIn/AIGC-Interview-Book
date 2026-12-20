# 2088. 统计农场中肥沃金字塔的数目

[力扣中国站原题](https://leetcode.cn/problems/count-fertile-pyramids-in-a-land/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

在二进制网格中统计全部高度至少为二且内部格子全为一的正向和倒向金字塔。

## 双向滚动计算每个顶点的最大金字塔高度

逐行计算以当前格为顶点、朝上一行延伸的最大高度。若顶点和正上方有一，就让左右上方两个子金字塔中较矮的高度加一。再翻转扫描方向计算另一类。

## 为什么成立

两个斜邻点对应的子金字塔从距离顶点两行开始完整覆盖各层宽度，紧邻层还缺中央格，单独检查正上方即可补齐。最大高度为 h 时高度二到 h 的所有形状都合法，贡献 h−1。

## Python 3 实现

```python
class Solution:
    def countPyramids(self, grid):
        def count(rows):
            prev = [0] * len(grid[0])
            ans = 0
            for row in rows:
                cur = row.copy()
                for j in range(1, len(row) - 1):
                    if row[j] and prev[j]:
                        h = min(prev[j - 1], prev[j + 1])
                        cur[j] += h
                        ans += h
                prev = cur
            return ans

        return count(grid) + count(reversed(grid))
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

边缘格不能形成高度二的顶点，但若为一仍能作更大形状的底层。高度一不计入答案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
