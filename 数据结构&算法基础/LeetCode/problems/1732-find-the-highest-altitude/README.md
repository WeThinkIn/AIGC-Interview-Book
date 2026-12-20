# 1732. 找到最高海拔

[力扣中国站原题](https://leetcode.cn/problems/find-the-highest-altitude/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从海拔零出发，根据每段路的海拔变化求途中最高海拔。

## 在海拔增量的前缀和中取最大值

依次累加每段增量，将初始零与所有累积结果一起比较。

## 为什么成立

到任一点的海拔等于此前所有增量之和，枚举这些前缀便遍历了全程各点。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def largestAltitude(self, gain):
        return max(accumulate(gain, initial=0))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全程都在下降时，起点就是最高点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
