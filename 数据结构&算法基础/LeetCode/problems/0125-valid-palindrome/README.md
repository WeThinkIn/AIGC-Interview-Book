# 125. 验证回文串

[力扣中国站原题](https://leetcode.cn/problems/valid-palindrome/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/valid-palindrome/submissions/764041610/)已核对 494/494 个用例。运行时间 1 ms，击败 **99.62%**，内存 19.2 MB，击败 97.61%。 [查看同语言对比](../../官方判题.md)

忽略非字母数字和大小写，判断字符串是否为回文。

## 跳过非字母数字，双向比较

左右指针各自跳过不参与比较的字符。遇到两个有效字符时按小写形式比较，再一起向内移动。

## 为什么成立

每次比较的正是过滤后字符串尚未匹配的两端。任意一次不等都否定了回文条件。

## Python 3 实现

```python
class Solution:
    def isPalindrome(self, s):
        i, j = 0, len(s) - 1
        while i < j:
            a, b = s[i], s[j]
            if not a.isalnum():
                i += 1
            elif not b.isalnum():
                j -= 1
            elif a.lower() != b.lower():
                return False
            else:
                i += 1
                j -= 1
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 一次删除 ASCII 标点与空白

按可打印 ASCII 的限制，用字符转换表删除标点和空白。将剩余字符统一转为小写，和逆序副本比较。

可打印 ASCII 中去掉标点与空格后，余下的恰好是英文字母和数字。清洗后的字符串等于其逆序串正是回文条件。

时间为 O(n)，辅助空间为 O(n)。只有符号时得到空串，结果为真。额外存储清洗和反转结果，仅适用于题设字符集。

```python
from string import punctuation, whitespace


class Solution:
    def isPalindrome(self, s):
        clean = s.translate(str.maketrans("", "", punctuation + whitespace)).lower()
        return clean == clean[::-1]
```

## 边界与验证

空字符串或仅有标点的字符串会自然返回真。输入限定为 ASCII，不需要额外的 Unicode 归一化。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
