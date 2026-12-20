# 1250. 检查「好数组」

[力扣中国站原题](https://leetcode.cn/problems/check-if-it-is-a-good-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

判断能否从数组中选一些数并分别乘以整数，使乘积之和恰好为一。

## 用裴蜀定理判断整数线性组合

逐个求前缀最大公约数。一旦它降到一即可成功，否则遍历结束后没有可行组合。

## 为什么成立

任何整数线性组合都必须是所有元素最大公约数的倍数。裴蜀定理说明最大公约数自身也能表示成这样的组合，因此能表示一恰好等价于最大公约数为一。

## Python 3 实现

```python
from math import gcd


class Solution:
    def isGoodArray(self, nums):
        d = 0
        for x in nums:
            d = gcd(d, x)
            if d == 1:
                return True
        return False
```

时间为 O(n log M)，M 为数组最大值，辅助空间为 O(1)。

## 边界与验证

允许系数为零或负数，未选择的元素可以视为系数为零。单个一已经足够。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 最大公约数 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
