# 984. 不含 AAA 或 BBB 的字符串

[力扣中国站原题](https://leetcode.cn/problems/string-without-aaa-or-bbb/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

恰好使用 a 个字母 a 和 b 个字母 b，构造不出现三个连续相同字母的字符串。

## 优先消耗剩余较多的字符，连续两次后强制切换

若末尾已经有两个相同字母，只能选择另一种。否则优先放入剩余次数更多的字母，使数量较多的一侧尽早减少。

## 为什么成立

一种字符至多能在另一种字符划出的每个间隙放两个。可行状态下，强制切换是唯一合法选择。没有强制要求时，优先消耗较多一侧能够保留足够的分隔字符。

## Python 3 实现

```python
class Solution:
    def strWithout3a3b(self, a, b):
        out = []
        while a + b:
            if len(out) >= 2 and out[-1] == out[-2]:
                pick_a = out[-1] == "b"
            else:
                pick_a = a >= b
            if pick_a:
                out.append("a")
                a -= 1
            else:
                out.append("b")
                b -= 1
        return "".join(out)
```

时间为 O(a+b)，辅助空间为 O(a+b) 拼接缓冲。

## 边界与验证

题目保证存在解。两种字符都用完时返回空后缀，某种字符为零时也要遵守连续长度上限。

本地通过 2 组公开输入和 260 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
