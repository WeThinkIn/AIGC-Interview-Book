# 97. 交错字符串

[力扣中国站原题](https://leetcode.cn/problems/interleaving-string/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/interleaving-string/submissions/764158576/)已核对 107/107 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 90.40%。 [查看同语言对比](../../官方判题.md)

判断第三个字符串能否由另外两个字符串交错组成，各自内部顺序不能改变。

## 滚动维护两个前缀的交错可达性

先检查总长度。以较短串为列，状态表示两个前缀能否恰好拼出目标的同长度前缀。读入新字符时，分别尝试把它接在第一串或第二串的末尾。

## 为什么成立

若最后一项来自第一串，就从旧行同列转移。若来自第二串，就从本行前一列转移。两类来源覆盖所有可能，满足任一类即可。

## Python 3 实现

```python
class Solution:
    def isInterleave(self, s1: str, s2: str, s3: str) -> bool:
        if len(s1) + len(s2) != len(s3):
            return False
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        dp = [True] + [False] * len(s2)
        for j, ch in enumerate(s2, 1):
            dp[j] = dp[j - 1] and ch == s3[j - 1]
        for i, x in enumerate(s1, 1):
            dp[0] = dp[0] and x == s3[i - 1]
            for j, y in enumerate(s2, 1):
                ch = s3[i + j - 1]
                dp[j] = (dp[j] and x == ch) or (dp[j - 1] and y == ch)
        return dp[-1]
```

时间为 O(mn + m + n)，辅助空间为 O(min(m,n) + 1)。

## 对照实现 · 沿反对角线用位集推进交错前缀

匹配目标串前 k 位后，以置位 i 表示第一个串已用 i 位，第二个串便使用了 k 减 i 位。预存第一个串的正序和第二个串的逆序字符掩码，移位对齐后同时推进所有可行位置。

使用第一个串时匹配的置位左移一位，使用第二个串时置位下标不变。两个集合取并恰好列出所有下一步交错方案。

时间为 O((m+n)⌈(m+n)/w⌉)，w 为整数存储块的位数，辅助空间为 O(m+n)，字符集大小固定。长度不符或没有任何可行置位时立即返回。移位量可能为负，需要改向左移。

```python
class Solution:
    def isInterleave(self, s1, s2, s3):
        if len(s1) + len(s2) != len(s3):
            return False
        if len(s1) > len(s2):
            s1, s2 = s2, s1
        n = len(s1)
        a, b = {}, {}
        for i, c in enumerate(s1):
            a[c] = a.get(c, 0) | (1 << i)
        for j, c in enumerate(reversed(s2)):
            b[c] = b.get(c, 0) | (1 << j)
        mask = 1
        for k, c in enumerate(s3):
            shift = len(s2) - 1 - k
            bits = b.get(c, 0)
            mask = ((mask & a.get(c, 0)) << 1) | (
                mask & ((bits >> shift) if shift >= 0 else (bits << -shift))
            )
            if not mask:
                return False
        return bool(mask & (1 << n))
```

## 边界与验证

两个串的当前字符可能都等于目标字符，只做局部贪心会丢失另一种切分。空前缀需要单独初始化。

本地通过 3 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
