# 754. 到达终点数字

[力扣中国站原题](https://leetcode.cn/problems/reach-a-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/reach-a-number/submissions/764156806/)已核对 73/73 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 76.92%。 [查看同语言对比](../../官方判题.md)

第 i 步可以向两侧移动 i 格，求到达目标的最少步数。

## 三角数下界与奇偶性修正

先假设每一步都朝目标移动，用整数平方根找到首个总步长足够大的步数。超出量若为奇数，再加一或两步直到成为偶数。

## 为什么成立

反向走某些步会使位移减少它们总和的两倍。一到 k 可以凑成零到总和之间的所有整数，因此超出量为非负偶数就是充要条件。相邻两个步长总有一个奇数，至多补两步。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def reachNumber(self, target):
        x = abs(target)
        k = (isqrt(8 * x + 1) - 1) // 2
        total = k * (k + 1) // 2
        if total < x:
            k += 1
            total += k
        if (total - x) % 2 == 0:
            return k
        return k + 1 if k % 2 == 0 else k + 2
```

时间为 O(1)，按题设整数范围，辅助空间为 O(1)。

## 边界与验证

先取绝对值利用对称性。整数平方根避免恰在三角数边界时发生舍入。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
