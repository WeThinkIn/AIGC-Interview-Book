# 2013. 检测正方形

[力扣中国站原题](https://leetcode.cn/problems/detect-squares/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

动态加入平面上的点，查询给定点能与多少组三个已加入点组成轴对齐的正方形。

## 枚举同列顶点，用另外两点频次求积

按横坐标分列记录纵坐标频次。选择同列的另一顶点后，用纵坐标差确定边长，查找左右两侧可能的另一列。

## 为什么成立

每个合法正方形具有唯一的同列另一顶点及唯一的横向延伸方向。固定它们后其余坐标确定，三个点的副本可以独立选择，数量是三者频次之积。

## Python 3 实现

```python
from collections import defaultdict, Counter


class DetectSquares:
    def __init__(self):
        self.cols = defaultdict(Counter)

    def add(self, point):
        x, y = point
        self.cols[x][y] += 1

    def count(self, point):
        x, y = point
        ans = 0
        for b, c in self.cols.get(x, {}).items():
            if b == y:
                continue
            d = b - y
            for a in (x - d, x + d):
                col = self.cols.get(a)
                if col:
                    ans += c * col[y] * col[b]
        return ans
```

时间为 添加 O(1)，查询 O(h) 期望，h 为同列不同点数，辅助空间为 O(P)，P 为不同点数。

## 边界与验证

边长必须大于零。查询点本身不需要提前加入，也不乘查询点的频次。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
