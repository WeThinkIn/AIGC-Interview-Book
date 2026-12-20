# 587. 安装栅栏

[力扣中国站原题](https://leetcode.cn/problems/erect-the-fence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/erect-the-fence/submissions/764148629/)已核对 88/88 个用例。运行时间 27 ms，击败 **92.11%**，内存 19.5 MB，击败 94.74%。 [查看同语言对比](../../官方判题.md)

用最短围栏围住平面中的所有树，找出所有恰好位于边界上的树。

## 用单调链保留凸包边上的共线点

按横纵坐标排序，正向和反向各构造一条凸包链。当末尾两点和新点产生严格右转时，删除中间点，保留共线情形。

## 为什么成立

严格右转说明中间点偏向当前凸包链的内部，不能成为这一侧支撑边的边界点。正反两条链合起来覆盖整个边界，每个点在每条链中至多进出一次。

## Python 3 实现

```python
class Solution:
    def outerTrees(self, trees):
        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def chain(points):
            stack = []
            for p in points:
                while len(stack) > 1 and cross(stack[-2], stack[-1], p) < 0:
                    stack.pop()
                stack.append(p)
            return stack

        pts = sorted(trees)
        if len(pts) < 4:
            return pts
        res = chain(pts)[:-1] + chain(reversed(pts))[:-1]
        return [list(p) for p in dict.fromkeys(map(tuple, res))]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

所有点共线时上下两条链包含相同的点，末尾还需要去重。叉积使用整数可避免浮点误差。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 凸包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
