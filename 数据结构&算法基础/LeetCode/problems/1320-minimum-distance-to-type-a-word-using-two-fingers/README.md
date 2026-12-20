# 1320. 二指输入的的最小距离

[力扣中国站原题](https://leetcode.cn/problems/minimum-distance-to-type-a-word-using-two-fingers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

在六列键盘上用两个初始位置任意的手指输入单词，求最短总移动距离。

## 相对单指路线维护换手节省量

先把连续字母间的距离计入单指基准。按闲置手指所在键保存最大节省量。如果换手，原活动手指留在上一个键，只需更新这个状态。

## 为什么成立

不换手的移动与基准相同，节省量不变。换手时节省的是基准本步距离减去闲置手指到下一键的距离，枚举所有闲置位置取最大即可。

## Python 3 实现

```python
class Solution:
    def minimumDistance(self, word):
        keys = [ord(x) - 65 for x in word]
        dist = [
            [abs(i // 6 - j // 6) + abs(i % 6 - j % 6) for j in range(26)]
            for i in range(26)
        ]
        saved = [0] * 26
        total = 0
        for a, b in zip(keys, keys[1:]):
            cost = dist[a][b]
            total += cost
            saved[a] = max(saved[a], cost + max(x - y for x, y in zip(saved, dist[b])))
        return total - max(saved)
```

时间为 O(26n+26²)，辅助空间为 O(n+26²)。

## 边界与验证

初始闲置手指可以在任何键上，所以每个状态从零开始。连续输入相同字母时基准距离为零。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
