# 2579. 统计染色格子数

[力扣中国站原题](https://leetcode.cn/problems/count-total-number-of-colored-cells/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从一个格子开始，每分钟把已着色格的相邻格也染色，求第 n 分钟后的格子数。

## 按曼哈顿距离累加菱形外圈

第一分钟只有中心，之后每轮增加一个等曼哈顿距离的外圈。把各圈大小相加。

## 为什么成立

距离中心为 d 的正距离外圈有四段，每段计入一个端点时有 d 格。距离一到 n 减一的圈共增加二乘 n 乘 n 减一格。

## Python 3 实现

```python
class Solution:
    def coloredCells(self, n):
        return 1 + 2 * n * (n - 1)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

第一分钟没有外圈，公式直接给出一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
