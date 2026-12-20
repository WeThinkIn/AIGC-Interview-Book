# 833. 字符串中的查找与替换

[力扣中国站原题](https://leetcode.cn/problems/find-and-replace-in-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

按原串给出的多个位置同时尝试匹配和替换，保留未匹配的内容。

## 按原下标检查并顺序拼接替换片段

将操作按原始位置排序。匹配成功时输出上次处理位置到本次起点的原文，以及替换串，再越过原来的匹配长度。

## 为什么成立

所有判断都从未改动的原串读取，互不重叠的成功区间能把原串切成保留段和替换段，按原顺序拼接不会改变后续下标。

## Python 3 实现

```python
class Solution:
    def findReplaceString(self, s, indices, sources, targets):
        parts = []
        cursor = 0
        for i, old, new in sorted(zip(indices, sources, targets)):
            if s.startswith(old, i):
                parts.append(s[cursor:i])
                parts.append(new)
                cursor = i + len(old)
        parts.append(s[cursor:])
        return "".join(parts)
```

时间为 O(k log k + L)，L 为输入输出字符总数，下标各异时，辅助空间为 O(k+L)。

## 边界与验证

未匹配时不能移动已输出的边界。最后一段原文需要单独追加。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
