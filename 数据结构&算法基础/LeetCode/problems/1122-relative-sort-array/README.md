# 1122. 数组的相对排序

[力扣中国站原题](https://leetcode.cn/problems/relative-sort-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

将第一数组按第二数组给出的优先次序排列，余下元素按数值升序追加。

## 先发放指定次序的元素，再排序其他键

统计每种值的出现次数。按第二数组次序取出对应计数并写入结果，最后只排序仍未使用的不同值。

## 为什么成立

每种值仅在被取出时一次性写出全部副本。先写指定键再写其余有序键，满足两个部分的次序约束。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def relativeSortArray(self, arr1, arr2):
        freq = Counter(arr1)
        result = []
        for x in arr2:
            result.extend([x] * freq.pop(x))
        for x in sorted(freq):
            result.extend([x] * freq[x])
        return result
```

时间为 期望 O(n+m+u log u)，辅助空间为 O(n)。

## 边界与验证

只有未被指定的不同值数 u 参与排序。m 和 n 是两个输入数组的长度。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 冒泡排序 · 计数排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
