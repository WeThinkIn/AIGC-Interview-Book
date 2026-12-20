# 397. 整数替换

[力扣中国站原题](https://leetcode.cn/problems/integer-replacement/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/integer-replacement/submissions/764159577/)已核对 47/47 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 54.55%。 [查看同语言对比](../../官方判题.md)

偶数必须减半，奇数可加一或减一，求到达一的最少步数。

## 奇数时优先走向四的倍数

偶数直接右移。奇数若末两位为 01 就减一，末两位为 11 就加一，唯独 3 直接减一。

## 为什么成立

记最少次数为 f，则 f(2a)=1+f(a)，f(2a+1)=2+min(f(a),f(a+1))。由这两式归纳可得相邻正整数的最少次数相差至多一。因此奇数 2a+1 大于一时，它所需的次数不会少于左右两个偶数中的任何一个。奇数调整并减半后，两种候选相邻，优先选其中的偶数即可。

## Python 3 实现

```python
class Solution:
    def integerReplacement(self, n):
        steps = 0
        while n != 1:
            if not n & 1:
                n >>= 1
            elif n == 3 or n & 3 == 1:
                n -= 1
            else:
                n += 1
            steps += 1
        return steps
```

时间为 O(log n)，辅助空间为 O(1)。

## 对照实现 · 把连续的除二操作批量移位

奇数优先转向四的倍数，三单独减一。之后用最低置位的下标统计末尾零数，一次性消去所有必做的除二操作。

偶数只能减半。奇数的两个选择在减半后变成相邻整数，偶数侧可以直接再减半，奇数侧要先加减一，最多能与它打平。三的较小分支已抵达一，所以例外。

时间为 O(log n)，辅助空间为 O(1)。到达一时退出。中间值可能超过有符号三十二位，Python 整数可以直接处理。

```python
class Solution:
    def integerReplacement(self, n):
        steps = 0
        while n > 1:
            if n & 1:
                n += 1 if n > 3 and n & 2 else -1
                steps += 1
            shifts = (n & -n).bit_length() - 1
            n >>= shifts
            steps += shifts
        return steps
```

## 边界与验证

3 减半前若走向 4 会多一步，须选 2。Python 能容纳最大有符号整数加一后的值。

本地通过 3 组公开输入和 1076 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 位运算 · 记忆化 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
