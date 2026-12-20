# LCP 42. 玩具套圈

[力扣中国站原题](https://leetcode.cn/problems/vFjcfV/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给出玩具的圆心和半径，以及一批等大的圆圈，统计被至少一个圈完整覆盖的玩具数量。

## 按横坐标分组，二分查找最近的圈心

用圈的半径减去玩具半径得到允许的圆心距离 d。把 m 个圈按横坐标分组，组内对纵坐标排序。对每个玩具，只访问相差不超过 d 的整数横坐标，在对应组内二分查找。

## 为什么成立

固定横坐标后，欧氏距离只随纵坐标之差的绝对值增大。二分位置和它的前一个位置至少有一个最近，比较距离平方就能判断整组是否存在合适的圈。n 是玩具数，r 是圈的半径，至多为 10。

## Python 3 实现

```python
from bisect import bisect_left
from collections import defaultdict


class Solution:
    def circleGame(self, toys, circles, r):
        rows = defaultdict(list)
        for x, y in circles:
            rows[x].append(y)
        for ys in rows.values():
            ys.sort()
        result = 0
        for x, y, radius in toys:
            gap = r - radius
            if gap < 0:
                continue
            for col in range(x - gap, x + gap + 1):
                ys = rows.get(col)
                if ys:
                    slack = gap * gap - (col - x) ** 2
                    k = bisect_left(ys, y)
                    if (k < len(ys) and (ys[k] - y) ** 2 <= slack) or (
                        k and (ys[k - 1] - y) ** 2 <= slack
                    ):
                        result += 1
                        break
        return result
```

时间为 O(m log(m+1) + nr log(m+1))，辅助空间为 O(m)。

## 边界与验证

玩具比圈大时直接跳过。圆周内切也算套中，命中后要停止继续统计同一个玩具。

本地通过 2 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
