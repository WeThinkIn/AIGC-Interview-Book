# 12. 整数转罗马数字

[力扣中国站原题](https://leetcode.cn/problems/integer-to-roman/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/integer-to-roman/submissions/764033244/)已核对 3999/3999 个用例。运行时间 2 ms，击败 **82.26%**，内存 19 MB，击败 78.55%。 [查看同语言对比](../../官方判题.md)

把 1 至 3999 的整数转换成规范罗马数字。

## 分别编码十进制的四个数位

把千、百、十、个四个数位拆开。各位分别查表，按从高到低的顺序拼接。表中已写入 4 和 9 对应的减法组合。

## 为什么成立

罗马数字的规范写法按数位依次编码。每个数位唯一决定这一段符号，四段拼接即可。题目只涉及固定的四位数。

## Python 3 实现

```python
class Solution:
    def intToRoman(self, num: int) -> str:
        return (
            ("", "M", "MM", "MMM")[num // 1000]
            + ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM")[
                num // 100 % 10
            ]
            + ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC")[
                num // 10 % 10
            ]
            + ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")[num % 10]
        )
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

例如 49 应拆成 40 和 9，得到 XLIX，不能把 1 从 50 中一次减去。

本地通过 3 组公开输入和 3999 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
