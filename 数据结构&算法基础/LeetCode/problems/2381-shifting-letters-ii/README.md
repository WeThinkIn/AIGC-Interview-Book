# 2381. 字母移位 II

[力扣中国站原题](https://leetcode.cn/problems/shifting-letters-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

多次让指定闭区间内的字母向前或向后循环移动一位，返回最终字符串。

## 差分累加所有区间字母位移

每次操作只在左边界累加位移，并在右边界后一位抵消。扫描字符时维护差分前缀，按累计偏移更新字母编号并对二十六取模。

## 为什么成立

同一位置上的多次循环位移可以直接相加，差分前缀在每个位置恰好包含所有覆盖该位置的操作。取模后编号总会回到字母表范围内。

## Python 3 实现

```python
class Solution:
    def shiftingLetters(self, s, shifts):
        diff = [0] * (len(s) + 1)
        for left, right, direction in shifts:
            step = 2 * direction - 1
            diff[left] += step
            diff[right + 1] -= step
        out = []
        value = 0
        for i, ch in enumerate(s):
            value += diff[i]
            out.append(chr((ord(ch) - 97 + value) % 26 + 97))
        return "".join(out)
```

时间为 O(n + q)，辅助空间为 O(n)。

## 边界与验证

向前和向后对应正负位移。额外预留末尾位置，以便处理一直延伸到末字符的区间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
