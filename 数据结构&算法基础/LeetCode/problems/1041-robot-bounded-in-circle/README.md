# 1041. 困于环中的机器人

[力扣中国站原题](https://leetcode.cn/problems/robot-bounded-in-circle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

无限重复前进和左右转向指令，判断机器人是否始终被限制在有限区域内。

## 观察一轮指令后的位移和朝向

从原点向北执行一轮。若回到原点，或结束方向与起始方向不同，就判定轨迹有界。

## 为什么成立

方向不变且位移非零时，位移向量会被反复累加。若朝向发生变化，后续每轮位移会按相同角度旋转，至多四轮向量和归零且恢复原朝向。

## Python 3 实现

```python
class Solution:
    def isRobotBounded(self, instructions):
        x = y = d = 0
        dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))
        for c in instructions:
            if c == "G":
                dx, dy = dirs[d]
                x += dx
                y += dy
            elif c == "R":
                d = (d + 1) % 4
            else:
                d = (d - 1) % 4
        return (x == 0 and y == 0) or d != 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只有转向没有前进时始终停在原点。一轮未回到原点也可能有界。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
