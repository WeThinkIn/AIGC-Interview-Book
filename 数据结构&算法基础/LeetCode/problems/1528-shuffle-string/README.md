# 1528. 重新排列字符串

[力扣中国站原题](https://leetcode.cn/problems/shuffle-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

将每个原始字符移动到下标数组指定的最终位置。

## 按目标下标散写字符

建立同样长度的字符列表，依次把原字符放进它给定的目标位置，再一次性拼接。

## 为什么成立

下标数组是一个排列，因此每个目标位置恰好写入一次。每次写入的字符都是题目指定的来源。

## Python 3 实现

```python
class Solution:
    def restoreString(self, s, indices):
        out = [""] * len(s)
        for ch, i in zip(s, indices):
            out[i] = ch
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

下标说明原字符要去哪里，方向不能颠倒。相同字符可以对应不同下标。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
