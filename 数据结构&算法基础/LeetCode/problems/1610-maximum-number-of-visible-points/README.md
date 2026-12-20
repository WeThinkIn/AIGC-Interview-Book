# 1610. 可见点的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-visible-points/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

固定观察点并任意旋转给定角度的视野，求最多能看到的点数。

## 极角排序后展开圆周滑动窗口

先单独统计与观察点重合的点，其余转为极角。排序后复制一份并加上整周角，在展开序列里维护角度跨度不超过限制的最长窗口。

## 为什么成立

任意最佳视野都可把左边界旋到某个被覆盖的点而不损失覆盖。跨越角度断点的扇区在复制后的序列中也是连续区间。

## Python 3 实现

```python
from math import atan2, pi, radians


class Solution:
    def visiblePoints(self, points, angle, location):
        a, b = location
        dirs = []
        same = 0
        for x, y in points:
            if x == a and y == b:
                same += 1
            else:
                dirs.append(atan2(y - b, x - a))
        dirs.sort()
        n = len(dirs)
        dirs.extend([x + 2 * pi for x in dirs])
        span = radians(angle) + 1e-12
        best = left = 0
        for j, x in enumerate(dirs):
            while x - dirs[left] > span or j - left >= n:
                left += 1
            best = max(best, j - left + 1)
        return best + same
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

边界上的点计入，比较时给弧度留微小容差。重合点始终可见，窗口长度不能超过原有方向总数。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
