# 2081. k 镜像数字的和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-k-mirror-numbers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求最小的 n 个在十进制和 k 进制下都回文的正整数之和。

## 按十进制长度枚举回文半串并验证另一进制

按半串位数递增，先构造奇长度回文再构造偶长度回文。反复除以 k 取余，将数位反向拼回，检查是否仍等于原数。

## 为什么成立

每个十进制回文都由前半部分和奇偶性唯一决定。同长度下半串越大原数越大，按顺序构造不会重复或漏掉更小候选。另一进制反转后相等恰好表示也回文。

## Python 3 实现

```python
class Solution:
    def kMirror(self, k, n):
        def mirror(n):
            x = n
            rev = 0
            while x:
                x, d = divmod(x, k)
                rev = rev * k + d
            return rev == n

        ans = 0
        lo = 1
        while True:
            for odd in (True, False):
                for h in range(lo, lo * 10):
                    s = str(h)
                    x = int(s + (s[:-1] if odd else s)[::-1])
                    if mirror(x):
                        ans += x
                        n -= 1
                        if not n:
                            return ans
            lo *= 10
```

时间为 O(PD)，P 为枚举的十进制回文数，D 为最大进制位数，辅助空间为 O(D)。

## 边界与验证

不从零开始枚举。奇数长度的中心数位只能出现一次，不能一同镜像。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
