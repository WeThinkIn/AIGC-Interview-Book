# LCR 018. 验证回文串

[力扣中国站原题](https://leetcode.cn/problems/XltzEq/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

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

## 边界与验证

空字符串或仅有标点的字符串会自然返回真。输入限定为 ASCII，不需要额外的 Unicode 归一化。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
