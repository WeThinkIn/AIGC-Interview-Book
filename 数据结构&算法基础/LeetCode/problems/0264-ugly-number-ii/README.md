# 264. 丑数 II

[力扣中国站原题](https://leetcode.cn/problems/ugly-number-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/ugly-number-ii/submissions/764145596/)已核对 596/596 个用例。运行时间 29 ms，击败 **99.04%**，内存 19.2 MB，击败 63.56%。 [查看同语言对比](../../官方判题.md)

求第 n 个只含质因数二、三、五的正整数，序列从一开始。

## 合并二倍、三倍与五倍三个递增序列

对已有丑数分别乘二、三、五形成三个递增候选序列。用三个下标标记各序列中第一个尚未输出的值，每步取最小值。

## 为什么成立

每个大于一的丑数除去任意一个质因数后仍为更小的丑数，因此必来自这三个序列之一。最小未输出项就是下一个丑数。

## Python 3 实现

```python
class Solution:
    def nthUglyNumber(self, n):
        values = [1]
        a = b = c = 0
        for _ in range(1, n):
            x = min(values[a] * 2, values[b] * 3, values[c] * 5)
            values.append(x)
            if values[a] * 2 == x:
                a += 1
            if values[b] * 3 == x:
                b += 1
            if values[c] * 5 == x:
                c += 1
        return values[-1]
```

时间为 O(n)，辅助空间为 O(n)。

## 对照实现 · 保留三条倍数序列当前的候选值

以一为起点缓存三条倍数序列的首个未用值。每次选择最小者，只重新计算本轮被取走的候选。

除了最小值一，每个合法数都能除以 2、3、5 中的一个得到更小的合法数。因此三条有序序列覆盖所有后继，取最小并同时推进所有相等项能保持严格递增。

时间为 O(n)，辅助空间为 O(n)。六同时来自二的倍数和三的倍数，两个指针都要移动。n 为一时直接读取初始值。

```python
class Solution:
    def nthUglyNumber(self, n):
        values = [1] * n
        a = b = c = 0
        x, y, z = 2, 3, 5
        for i in range(1, n):
            nxt = x if x < y else y
            if z < nxt:
                nxt = z
            values[i] = nxt
            if x == nxt:
                a += 1
                x = values[a] * 2
            if y == nxt:
                b += 1
                y = values[b] * 3
            if z == nxt:
                c += 1
                z = values[c] * 5
        return values[-1]
```

## 边界与验证

同一数可能由多个序列生成。所有命中的下标都要前进，不能用互斥的分支。

本地通过 2 组公开输入和 11 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 数学 · 动态规划 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
