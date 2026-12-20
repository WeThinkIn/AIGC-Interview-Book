# 2060. 同源字符串检测

[力扣中国站原题](https://leetcode.cn/problems/check-if-an-original-string-exists-given-two-encoded-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

两个字符串都用数字替换了一些连续的未知字母段，判断它们能否来自同一原串。

## 记录两个已解码前缀的长度差

记忆化搜索两串指针和第一个前缀多出的未匹配长度 d。优先推进较短一侧，读到连续数字时枚举数字段结束位置，读到明文字母时用对侧的空位抵消。

## 为什么成立

较长前缀未匹配的部分全是任意字母，因此只需知道长度。差值为零且双方都是明文时只能逐字符相等。每个数字段的所有合法拆法都由枚举前缀覆盖，最终两端同时耗尽且差值为零才可匹配。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def possiblyEquals(self, s1, s2):
        m, n = len(s1), len(s2)

        @lru_cache(None)
        def match(i, j, d):
            if i == m and j == n:
                return d == 0
            if d <= 0 and i < m and s1[i].isdigit():
                x = 0
                while i < m and s1[i].isdigit():
                    x = x * 10 + int(s1[i])
                    i += 1
                    if match(i, j, d + x):
                        return True
                return False
            if d >= 0 and j < n and s2[j].isdigit():
                x = 0
                while j < n and s2[j].isdigit():
                    x = x * 10 + int(s2[j])
                    j += 1
                    if match(i, j, d - x):
                        return True
                return False
            if d < 0:
                return i < m and match(i + 1, j, d + 1)
            if d > 0:
                return j < n and match(i, j + 1, d - 1)
            return i < m and j < n and s1[i] == s2[j] and match(i + 1, j + 1, 0)

        return match(0, 0, 0)
```

时间为 O(mnD) 状态，D 为可能的长度差种类数，辅助空间为 O(mnD)。

## 边界与验证

最长连续数字只有三位，每次只扩展较短侧，差的绝对值始终不超过 999。单个连续数字段可以表示若干个相邻长度。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
