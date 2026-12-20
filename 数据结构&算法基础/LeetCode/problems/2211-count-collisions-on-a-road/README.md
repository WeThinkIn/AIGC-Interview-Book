# 2211. 统计道路上的碰撞次数

[力扣中国站原题](https://leetcode.cn/problems/count-collisions-on-a-road/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

车辆向左、向右或静止，碰撞会使行驶车辆停下，求最终累计的碰撞次数。

## 去掉向外驶离的前后缀后统计行驶车辆

去掉最左连续左行车辆和最右连续右行车辆。在剩下的范围内，用总长度减去原本静止的车辆数。

## 为什么成立

迎面相撞贡献两次并停下两辆，撞上静止车贡献一次并停下一辆。两端驶离的车不会碰撞，其余每辆行驶车辆前方都有静止或反向的阻挡，最终都要停下。

## Python 3 实现

```python
class Solution:
    def countCollisions(self, directions):
        left = 0
        right = len(directions)
        while left < right and directions[left] == "L":
            left += 1
        while right > left and directions[right - 1] == "R":
            right -= 1
        return right - left - directions.count("S", left, right)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全部车辆同向时都能离开。静止车辆可以被多次撞到，但自身不会增加计数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
