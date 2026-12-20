# 2053. 数组中第 K 个独一无二的字符串

[力扣中国站原题](https://leetcode.cn/problems/kth-distinct-string-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

找出原数组中第 k 个只出现过一次的字符串。

## 统计频次后按原顺序寻找唯一字符串

先建立全部字符串的出现次数，再按输入顺序扫描，每遇到频次为一的字符串就把 k 减一，减到零时返回它。

## 为什么成立

先统计完整频次才能判断后面还有没有重复项。第二次遍历保持输入次序，计数只为唯一项改变，恰好定位所需排名。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def kthDistinct(self, arr, k):
        freq = Counter(arr)
        for s in arr:
            if freq[s] == 1:
                k -= 1
                if not k:
                    return s
        return ""
```

时间为 O(L) 期望，L 为所有字符串总长，辅助空间为 O(u)，u 为不同字符串数。

## 边界与验证

唯一项不足 k 个时返回空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
