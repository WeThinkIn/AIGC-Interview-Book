# 917. 仅仅反转字母

[力扣中国站原题](https://leetcode.cn/problems/reverse-only-letters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

颠倒字符串中的英文字母次序，其他字符的位置保持不变。

## 双指针只交换字母位置

从左右边界向中间移动，跳过非字母，找到两端字母时成对交换。

## 为什么成立

每次处理的正是剩余序列中首尾两字母，互换后它们到达最终位置。跳过的字符从未被写入。

## Python 3 实现

```python
class Solution:
    def reverseOnlyLetters(self, s):
        a = list(s)
        i, j = 0, len(a) - 1
        while i < j:
            if not a[i].isalpha():
                i += 1
            elif not a[j].isalpha():
                j -= 1
            else:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        return "".join(a)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

给定字符都在 ASCII 范围，字母大小写随字符移动。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
