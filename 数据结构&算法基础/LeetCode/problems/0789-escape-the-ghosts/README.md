# 789. 逃脱阻碍者

[力扣中国站原题](https://leetcode.cn/problems/escape-the-ghosts/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

在无障碍方格上每步移动一格或原地等待，判断能否先到达终点。

## 比较所有起点到终点的曼哈顿距离

计算自己沿最短路抵达终点的步数。只要另一个起点到终点的距离不大于该步数，对方就能先到或同时抵达。

## 为什么成立

若对方能在我的一条最短路径中途相遇，就可以沿剩余路线继续走到终点，最迟和我同时到。因此当所有对方到终点都更远时，最短路线全程也不会相遇。

## Python 3 实现

```python
class Solution:
    def escapeGhosts(self, ghosts, target):
        x, y = target
        steps = abs(x) + abs(y)
        return all(abs(i - x) + abs(j - y) > steps for i, j in ghosts)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

同时到达也不算成功，比较必须严格大于。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
