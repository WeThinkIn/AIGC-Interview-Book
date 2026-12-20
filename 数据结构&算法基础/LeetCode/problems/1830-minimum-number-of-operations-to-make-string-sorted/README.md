# 1830. 使字符串有序的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-make-string-sorted/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

反复按指定交换和反转操作把字符串变为升序，求需要执行多少次。

## 倒序统计多重集合排列的字典序名次

每次操作得到字典序紧邻的前一个不同排列。倒序扩展后缀，设旧后缀有 ways 种排法，新字符加入后频次为 c。首位比它小的排列数为 ways 乘以更小字符总次数再除以 c。

## 为什么成立

最长非递减后缀前的字符换成后缀中最大的较小字符，再令余下部分降序，正是前一排列。按首个不同位置统计更小排列时，多重集合公式中的分母只新增因子 c，固定较小字符又会约去它的频次，因此得到递推式。

## Python 3 实现

```python
class Solution:
    def makeStringSorted(self, s):
        mod = 1000000007
        inv = [0, 1]
        for i in range(2, len(s) + 1):
            inv.append(mod - mod // i * inv[mod % i] % mod)
        counts = [0] * 26
        ways = 1
        ans = 0
        for length, c in enumerate(reversed(s), 1):
            v = ord(c) - 97
            counts[v] += 1
            base = ways * inv[counts[v]] % mod
            ans = (ans + base * sum(counts[:v])) % mod
            ways = base * length % mod
        return ans
```

时间为 O(nΣ)，Σ=26，辅助空间为 O(n+Σ)。

## 边界与验证

重复字符不能视为不同排列。字符串长度小于模数，所有正频次都可使用模逆元相除。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
