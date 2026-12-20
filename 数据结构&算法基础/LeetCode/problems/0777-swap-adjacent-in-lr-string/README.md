# 777. 在 LR 字符串中交换相邻字符

[力扣中国站原题](https://leetcode.cn/problems/swap-adjacent-in-lr-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

判断能否按 L 只能左移、R 只能右移的交换规则得到目标串。

## 忽略空位后逐个核对次序与方向

在两个字符串中各用一个指针跳过 X，逐个比较剩余字符的种类和下标变化。

## 为什么成立

L 与 R 都不能跨过别的非空字符，因此相对顺序必须不变。满足方向约束时，先从左到右安置 L，再从右到左安置 R，各自所需的空位都可以依次腾出，因而条件也充分。

## Python 3 实现

```python
class Solution:
    def canTransform(self, start, result):
        i = j = 0
        n = len(start)
        while True:
            while i < n and start[i] == "X":
                i += 1
            while j < n and result[j] == "X":
                j += 1
            if i == n or j == n:
                return i == j
            c = start[i]
            if c != result[j] or (c == "L" and j > i) or (c == "R" and j < i):
                return False
            i += 1
            j += 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

必须同时耗尽非空字符。即使种类序列相同，也可能因移动方向不合法而无解。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
