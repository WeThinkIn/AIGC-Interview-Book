# 345. 反转字符串中的元音字母

[力扣中国站原题](https://leetcode.cn/problems/reverse-vowels-of-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/reverse-vowels-of-a-string/submissions/764045462/)已核对 481/481 个用例。运行时间 7 ms，击败 **91.30%**，内存 20.2 MB，击败 75.09%。 [查看同语言对比](../../官方判题.md)

反转字符串中所有元音的次序，其余字符位置保持不变。

## 从两侧寻找尚未交换的元音

左右游标向内移动，遇到非元音就跳过。两端都是元音时互换并同时收缩。

## 为什么成立

每次配对的都是剩余元音序列的首尾字符，交换后它们的位置已经固定。递推到空区间或单个字符就得到完整反转。

## Python 3 实现

```python
class Solution:
    def reverseVowels(self, s):
        a = list(s)
        vowels = set("aeiouAEIOU")
        i, j = 0, len(a) - 1
        while i < j:
            if a[i] not in vowels:
                i += 1
            elif a[j] not in vowels:
                j -= 1
            else:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        return "".join(a)
```

时间为 O(n)，辅助空间为 O(n)，用于可修改的字符列表。

## 边界与验证

大小写元音都要参与，并原样保留各字符的大小写。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
