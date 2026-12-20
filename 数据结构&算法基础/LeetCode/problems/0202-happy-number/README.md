# 202. 快乐数

[力扣中国站原题](https://leetcode.cn/problems/happy-number/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/happy-number/submissions/764145122/)已核对 423/423 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 35.35%。 [查看同语言对比](../../官方判题.md)

反复替换为十进制各位的平方和，判断能否到达 1。

## 数位平方和序列上的快慢指针

让两个游标分别前进一轮与两轮。快游标到达 1 即成功，否则两个游标相遇说明进入循环。

## 为什么成立

输入至多十位，首次变换后不超过 810，此后处在有限集合内。每个数只有唯一后继，有限状态下必会成环，环上相对步长为一的游标必然相遇。

## Python 3 实现

```python
class Solution:
    def isHappy(self, n):
        def step(x):
            s = 0
            while x:
                x, d = divmod(x, 10)
                s += d * d
            return s

        slow, fast = n, step(n)
        while fast != 1 and fast != slow:
            slow = step(slow)
            fast = step(step(fast))
        return fast == 1
```

时间为 O(log(n+1))，按题设整数范围，辅助空间为 O(1)。

## 对照实现 · 用访问集合识别重复的数位平方和

用十项查表计算数字平方，用集合记下经历的每个整数。遇见一或相同的数就结束。

变换是确定的，第一次出现重复值时，之后的所有值都会循环。至多十位的输入在一步后不超过 810，循环或到达一必定发生。

时间为 O(log(n+1))，辅助空间为 32 位输入下 O(1)。以集合空间换取每一轮只做一次数位变换。初值为一时不需要变换。

```python
class Solution:
    def isHappy(self, n):
        seen = set()
        squares = (0, 1, 4, 9, 16, 25, 36, 49, 64, 81)
        while n != 1 and n not in seen:
            seen.add(n)
            total = 0
            while n:
                n, d = divmod(n, 10)
                total += squares[d]
            n = total
        return n == 1
```

## 边界与验证

1 的后继仍是 1。两指针在 1 相遇也应返回真。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 数学 · 双指针 · Floyd 判圈算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
