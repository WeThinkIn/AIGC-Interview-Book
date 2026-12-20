# 1105. 填充书架

[力扣中国站原题](https://leetcode.cn/problems/filling-bookcase-shelves/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

按原顺序将书放入若干固定宽度的书架，每层高度为最高一本的高度，求最小总高度。

## 从末本书向前枚举同层范围

对前 i 本书枚举最后一层的首本书。向前扩展时更新总厚度和最高高度，一旦超过层宽 W 即停止。

## 为什么成立

任意合法摆放的最后一层都是前缀的一段连续后缀，确定该段后，之前各层的最小总高度由更短前缀的最优值给出。

## Python 3 实现

```python
class Solution:
    def minHeightShelves(self, books, shelfWidth):
        n = len(books)
        dp = [0] + [float("inf")] * n
        for i in range(1, n + 1):
            width = height = 0
            for j in range(i - 1, -1, -1):
                w, h = books[j]
                width += w
                if width > shelfWidth:
                    break
                height = max(height, h)
                dp[i] = min(dp[i], dp[j] + height)
        return dp[n]
```

时间为 O(n·min(n,W))，辅助空间为 O(n)。

## 边界与验证

书的厚度是正整数，最多向前考察 W 本。空前缀高度为零。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
