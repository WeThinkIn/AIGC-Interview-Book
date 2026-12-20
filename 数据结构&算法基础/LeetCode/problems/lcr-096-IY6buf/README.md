# LCR 096. 交错字符串

[力扣中国站原题](https://leetcode.cn/problems/IY6buf/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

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

## 边界与验证

两个串的当前字符可能都等于目标字符，只做局部贪心会丢失另一种切分。空前缀需要单独初始化。

本地通过 3 组公开输入和 32 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
