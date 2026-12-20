# 906. 超级回文数

[力扣中国站原题](https://leetcode.cn/problems/super-palindromes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计闭区间内既是回文数、又是某个回文正整数平方的数。

## 镜像生成回文平方根

先用整数平方根确定根的上下界，再按位数枚举前半段并镜像构造回文根。只对合法的根检查平方是否回文。

## 为什么成立

一个固定长度的正回文数由前半段唯一确定，前缀递增时生成的根也严格递增。正整数平方严格单调，不会重复统计。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def superpalindromesInRange(self, left, right):
        lo = int(left)
        hi = isqrt(int(right))
        first = isqrt(lo - 1) + 1
        answer = 0
        for length in range(len(str(first)), len(str(hi)) + 1):
            half = (length + 1) // 2
            for prefix in range(10 ** (half - 1), 10**half):
                s = str(prefix)
                root = int(s + s[-1 - length % 2 :: -1])
                if root > hi:
                    break
                if root >= first:
                    square = str(root * root)
                    answer += square == square[::-1]
        return answer
```

时间为 O(10^⌈d/2⌉·d)，d 为平方根位数，辅助空间为 O(d)。

## 边界与验证

奇数位镜像要跳过中心。上界低于第一个合法根时自然得到零，使用整数平方根避免端点舍入。

本地通过 2 组公开输入和 93 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
