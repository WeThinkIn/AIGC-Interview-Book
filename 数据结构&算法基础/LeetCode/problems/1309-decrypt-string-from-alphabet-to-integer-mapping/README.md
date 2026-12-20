# 1309. 解码字母到整数映射

[力扣中国站原题](https://leetcode.cn/problems/decrypt-string-from-alphabet-to-integer-mapping/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

将数字串中 1 到 9 和 10# 到 26# 的编码还原为小写字母。

## 从右往左识别带井号的编码

从末尾读到井号时一起取前两位，读到普通数字时只取一位。最后反转字母序列。

## 为什么成立

合法编码的最后一个字符唯一决定本段长度。去掉这段后，剩下的前缀仍由完整编码组成。

## Python 3 实现

```python
class Solution:
    def freqAlphabets(self, s):
        i = len(s)
        out = []
        while i:
            if s[i - 1] == "#":
                x = int(s[i - 3 : i - 1])
                i -= 3
            else:
                i -= 1
                x = int(s[i])
            out.append(chr(96 + x))
        return "".join(reversed(out))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

10# 中的零属于两位编码，不能独立映射。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
