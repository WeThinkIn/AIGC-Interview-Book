# 1776. 车队 II

[力扣中国站原题](https://leetcode.cn/problems/car-fleet-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

车辆同向行驶，追上前车后以较慢速度合并，求每辆车第一次追上前方车队的时间。

## 逆序维护碰撞前仍可追上的车队

从最前方往后扫描。若候选前车不慢，或它在被追上前就会与更前方车辆合并，则将其弹出，继续检查下一候选。用距离和速度差交叉相乘比较时刻。

## 为什么成立

车辆在第一次碰撞前速度不变。被淘汰的前车要么无法独立追上，要么在可追及前已变成其前方车队的一部分。首个满足条件的候选在追及时仍保持原速度，所得时间就是第一次碰撞时间。

## Python 3 实现

```python
class Solution:
    def getCollisionTimes(self, cars):
        out = [-1.0] * len(cars)
        stack = []
        for i in range(len(cars) - 1, -1, -1):
            x, v = cars[i]
            gap = rate = 0
            while stack:
                y, w, a, b = stack[-1]
                if v > w and (not b or (y - x) * b <= a * (v - w)):
                    gap, rate = y - x, v - w
                    out[i] = gap / rate
                    break
                stack.pop()
            stack.append((x, v, gap, rate))
        return out
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

多车同时碰撞也可取等号。没有前车可追上时为负一，最终输出时间时才做浮点除法。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 数学 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
