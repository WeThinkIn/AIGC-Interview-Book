# 848. 字母移位

[力扣中国站原题](https://leetcode.cn/problems/shifting-letters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

多次对字符串的前缀做循环移位，求最终字符串。

## 用后缀和一次求出各位置的移位量

从末尾向前累计移位量，每一步都对二十六取模，然后把当前字母转成零起点编号加上累计量。

## 为什么成立

位置 i 正好参与所有右端点至少为 i 的前缀操作。各次循环移位可以相加，这些操作的总效果就是后缀和。

## Python 3 实现

```python
class Solution:
    def shiftingLetters(self, s, shifts):
        out = list(s)
        offset = 0
        for i in range(len(s) - 1, -1, -1):
            offset = (offset + shifts[i]) % 26
            out[i] = chr(97 + (ord(s[i]) - 97 + offset) % 26)
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

越过 z 后从 a 重新开始；只需保留模二十六的余数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
