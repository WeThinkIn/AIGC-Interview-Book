# 134. 加油站

[力扣中国站原题](https://leetcode.cn/problems/gas-station/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/gas-station/submissions/764041699/)已核对 42/42 个用例。运行时间 19 ms，击败 **87.42%**，内存 25.7 MB，击败 50.99%。 [查看同语言对比](../../官方判题.md)

从空油箱出发绕行一周，返回可行的加油站编号，无解时返回 −1。

## 在最低前缀和之后出发

累计全程油量盈余，也累计从候选起点出发的盈余。一旦后者变负，就改从下一站出发并重新累计。

## 为什么成立

每次更换起点时都找到了更小的全局前缀和。最终起点之后的任意一段前缀盈余非负，绕过终点后的盈余还会加上非负的全程总量。

## Python 3 实现

```python
class Solution:
    def canCompleteCircuit(self, gas, cost):
        total = current = start = 0
        for i, (g, c) in enumerate(zip(gas, cost)):
            delta = g - c
            total += delta
            current += delta
            if current < 0:
                start = i + 1
                current = 0
        return start if total >= 0 else -1
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 先判总量，再找最小前缀

先检查汽油总量，油量不足就结束。否则按加油量减消耗量累加，记录前缀余额最低时已走过的站数。

从最低前缀后出发，到末尾任意一段的净收益都非负。绕回开头后，前缀差上再加非负的全程净收益，仍不会缺油。

时间为 O(n)，辅助空间为 O(1)。把空前缀的余额零也纳入比较。只在严格更小时更新，因此总量非负时不会选到数组末尾之外。

```python
from itertools import accumulate
from operator import sub


class Solution:
    def canCompleteCircuit(self, gas, cost):
        if sum(gas) < sum(cost):
            return -1
        start = low = 0
        for i, balance in enumerate(accumulate(map(sub, gas, cost)), 1):
            if balance < low:
                low, start = balance, i
        return start
```

## 边界与验证

局部亏损只淘汰当前一段。全程总量为负才说明任何起点都无法完成一圈。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
