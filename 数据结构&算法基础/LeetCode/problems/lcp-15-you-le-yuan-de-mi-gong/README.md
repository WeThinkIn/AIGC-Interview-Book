# LCP 15. 游乐园的迷宫

[力扣中国站原题](https://leetcode.cn/problems/you-le-yuan-de-mi-gong/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

无三点共线的平面点集中，构造一条恰好访问每个点一次且转向顺序指定的路径。

## 沿剩余点集的支撑边选择下一站

从字典序最小的点出发。若下一次要左转，就选择一条从当前点出发、其他剩余点全部位于左侧的边。右转则反过来。用叉积的符号不断更新候选点。

## 为什么成立

起点是凸包顶点，选到的支撑边另一端也在凸包上。删除当前点后，下一站仍处于剩余点集的边界，故能继续选极端方向。无论再选哪个后继，转向都已经满足。

## Python 3 实现

```python
class Solution:
    def visitOrder(self, points: list[list[int]], direction: str) -> list[int]:
        current = min(range(len(points)), key=points.__getitem__)
        remaining = [i for i in range(len(points)) if i != current]
        answer = [current]
        for turn in direction:
            x, y = points[current]
            pick = remaining[0]
            dx, dy = points[pick][0] - x, points[pick][1] - y
            for v in remaining:
                a, b = points[v][0] - x, points[v][1] - y
                cross = dx * b - dy * a
                if (turn == "L" and cross < 0) or (turn == "R" and cross > 0):
                    pick, dx, dy = v, a, b
            remaining.remove(pick)
            answer.append(pick)
            current = pick
        return answer + remaining
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

转向发生在即将选定的下一站。选边时应让未访问点全部留在所需的一侧，最后再接上唯一剩下的点。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
