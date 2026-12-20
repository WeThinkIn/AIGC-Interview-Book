# 313. 超级丑数

[力扣中国站原题](https://leetcode.cn/problems/super-ugly-number/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/super-ugly-number/submissions/764159049/)已核对 87/87 个用例。运行时间 284 ms，击败 **84.38%**，内存 22.8 MB，击败 65.00%。 [查看同语言对比](../../官方判题.md)

给定允许的全部质因子，求只含这些因子的第 n 个正整数。

## 合并各质数倍数构成的有序序列

从 1 开始，给每个质数维护一个已生成序列上的游标。各质数分别乘以当前所指的值，取最小乘积作为下一项，并移动所有命中的游标。

## 为什么成立

任一大于一的合法数都能除去一个允许的质因子得到更小的合法数。由此它必然出现在某个倍数序列中，按最小候选合并即可依序生成。

## Python 3 实现

```python
class Solution:
    def nthSuperUglyNumber(self, n, primes):
        ugly = [1] * n
        ptr = [0] * len(primes)
        values = primes[:]
        for i in range(1, n):
            x = min(values)
            ugly[i] = x
            for j, y in enumerate(values):
                if y == x:
                    ptr[j] += 1
                    values[j] = primes[j] * ugly[ptr[j]]
        return ugly[-1]
```

时间为 O(nk)，k 为质数个数，辅助空间为 O(n+k)。

## 对照实现 · 用堆合并质因子的倍数流

每个质数对应一列递增候选，第一项是它自己。堆顶给出当前最小候选，输出后仅让该列乘上下一个已生成的数。

每个非一的目标数都能除去一个允许的质因子得到更小的目标数，因此一定出现在某一列。合并后的相同候选会连续出现，只写入第一次即可。

时间为 O(k+M log(k+1))，k 为质数个数，M 为含重复项的出堆次数，辅助空间为 O(n+k)。第一项为一。相同的值可能由多个质因子产生，必须推进所有命中过的列，但只保留一个结果。

```python
from heapq import heapify, heapreplace


class Solution:
    def nthSuperUglyNumber(self, n, primes):
        a = [1]
        q = [(p, p, 0) for p in primes]
        heapify(q)
        while len(a) < n:
            x, p, i = q[0]
            if x != a[-1]:
                a.append(x)
            heapreplace(q, (p * a[i + 1], p, i + 1))
        return a[-1]
```

## 边界与验证

多个质数可能产生同一乘积，例如 2×3 和 3×2。必须同时推进它们，以免重复计数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
