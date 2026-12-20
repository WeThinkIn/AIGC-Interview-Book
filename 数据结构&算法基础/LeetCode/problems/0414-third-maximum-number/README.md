# 414. 第三大的数

[力扣中国站原题](https://leetcode.cn/problems/third-maximum-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/third-maximum-number/submissions/764048536/)已核对 35/35 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.4 MB，击败 95.69%。 [查看同语言对比](../../官方判题.md)

返回第三大的不同整数，不足三种时返回最大值。

## 维护三个不同的最大值

用三个递减变量保存目前最大的三个不同数。忽略重复项，再根据插入位置依次后移较小值。

## 为什么成立

新数只可能替换前三名中的某个位置或不入选。原本前三之外的值不会因加入新数而上升，因此只存三项已足够。

## Python 3 实现

```python
class Solution:
    def thirdMax(self, nums):
        a = b = c = float("-inf")
        for x in nums:
            if x == a or x == b or x == c:
                continue
            if x > a:
                a, b, c = x, a, b
            elif x > b:
                b, c = x, b
            elif x > c:
                c = x
        return c if c != float("-inf") else a
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

用负无穷初始化，避免和最小整数冲突。重复的最大值只算一名。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
