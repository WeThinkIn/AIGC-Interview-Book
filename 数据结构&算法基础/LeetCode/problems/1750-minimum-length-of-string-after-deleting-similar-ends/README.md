# 1750. 删除字符串两端相同字符后的最短长度

[力扣中国站原题](https://leetcode.cn/problems/minimum-length-of-string-after-deleting-similar-ends/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

可以删除由同一字符构成且互不相交的前缀和后缀，求最短剩余长度。

## 成对剥去两端的同字符段

当两端相同且至少有两个字符时，左右指针越过两侧的整段相同字符，继续处理剩余区间。

## 为什么成立

一端留下旧字符而另一端露出新字符会立刻停止，两端都留有旧字符则下次仍只能删它。直接删光两端整段总能得到不更长的结果。

## Python 3 实现

```python
class Solution:
    def minimumLength(self, s):
        i, j = 0, len(s) - 1
        while i < j and s[i] == s[j]:
            c = s[i]
            while i <= j and s[i] == c:
                i += 1
            while i <= j and s[j] == c:
                j -= 1
        return max(0, j - i + 1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

整个区间只含同一字符且长度至少为二时可一次清空。单个字符无法再删。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
