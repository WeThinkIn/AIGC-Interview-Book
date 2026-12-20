# 2156. 查找给定哈希值的子串

[力扣中国站原题](https://leetcode.cn/problems/find-substring-with-given-hash-value/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

字符从左到右依次乘以从零次开始的幂，找出最靠左且哈希值符合要求的定长子串。

## 从右向左滑动多项式哈希窗口

从右向左扫描。每步先乘底数，加上新字符的值，若窗口超长就扣掉右端移出字符乘以底数的 k 次幂，再取模。

## 为什么成立

原窗口的各幂次随左移增加一，新字符对应零次幂，超长项恰好升到 k 次幂。每次命中都覆盖记录，最后留下的便是最小起点。

## Python 3 实现

```python
class Solution:
    def subStrHash(self, s, power, modulo, k, hashValue):
        factor = pow(power, k, modulo)
        value = 0
        n = len(s)
        for i in range(n - 1, -1, -1):
            value = value * power + ord(s[i]) - 96
            if i + k < n:
                value -= (ord(s[i + k]) - 96) * factor
            value %= modulo
            if i + k <= n and value == hashValue:
                ans = i
        return s[ans : ans + k]
```

时间为 O(n)，辅助空间为 O(1)，不计结果子串。

## 边界与验证

底数和模数不必互质，整个过程无需模逆元。右端未凑满 k 个字符时不能比较。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 滑动窗口 · 哈希函数 · 滚动哈希

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
