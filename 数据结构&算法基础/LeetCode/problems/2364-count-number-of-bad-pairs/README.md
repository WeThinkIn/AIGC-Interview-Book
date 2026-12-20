# 2364. 统计坏数对的数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-bad-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

统计下标差不等于元素差的有序位置对，要求第一个下标更小。

## 用值减下标的频数扣除好数对

枚举右端下标 i，它前面共有 i 个候选左端。减掉此前元素值减下标与当前相同的次数，再将当前键加入频数表。

## 为什么成立

将好数对的等式移项，得到两个位置的元素减下标相等。频数表只保存已扫描位置，扣除这些好数对后剩下的就是以当前下标为右端的坏数对。

## Python 3 实现

```python
class Solution:
    def countBadPairs(self, nums):
        seen = {}
        bad = 0
        for i, x in enumerate(nums):
            key = x - i
            count = seen.get(key, 0)
            bad += i - count
            seen[key] = count + 1
        return bad
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

键可能是负数。先计数再更新可以排除位置与自身配对。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
