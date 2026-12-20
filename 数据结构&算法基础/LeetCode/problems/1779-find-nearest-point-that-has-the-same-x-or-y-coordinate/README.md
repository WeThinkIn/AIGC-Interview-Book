# 1779. 找到最近的有相同 X 或 Y 坐标的点

[力扣中国站原题](https://leetcode.cn/problems/find-nearest-point-that-has-the-same-x-or-y-coordinate/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

在横坐标或纵坐标相同的候选点中，返回曼哈顿距离最小的最早下标。

## 按索引顺序更新最近的同行或同列点

按输入顺序检查坐标，只在候选合法且距离严格更小时替换已记录的下标。

## 为什么成立

扫描后记录始终是已看合法点中的最小距离，距离相同时没有覆盖，就自然保留最小下标。

## Python 3 实现

```python
class Solution:
    def nearestValidPoint(self, x, y, points):
        best = float("inf")
        idx = -1
        for i, (a, b) in enumerate(points):
            if a == x or b == y:
                d = abs(x - a) + abs(y - b)
                if d < best:
                    idx, best = i, d
        return idx
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

点与查询位置重合时距离为零。不存在合法点时保留负一下标。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
