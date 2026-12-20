# LCR 168. 丑数

[力扣中国站原题](https://leetcode.cn/problems/chou-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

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

## 边界与验证

同一数可能由多个序列生成。所有命中的下标都要前进，不能用互斥的分支。

本地通过 1 组公开输入和 11 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 动态规划 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
