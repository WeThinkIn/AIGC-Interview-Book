# 893. 特殊等价字符串组

[力扣中国站原题](https://leetcode.cn/problems/groups-of-special-equivalent-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

只能交换同一奇偶下标上的字符，求所有单词的等价类数量。

## 分别规范化偶数位和奇数位

把每个单词的偶数下标字符和奇数下标字符各自排序，组成有序二元组，按该二元组去重。

## 为什么成立

合法交换不会改变两组字符的多重集合。反过来，只要对应组的字符及次数一致，就可以分别通过组内交换调整到同一顺序，因此二元组是完整的等价标识。

## Python 3 实现

```python
class Solution:
    def numSpecialEquivGroups(self, words):
        return len({(tuple(sorted(w[::2])), tuple(sorted(w[1::2]))) for w in words})
```

时间为 O(nL log(L+1))，辅助空间为 O(nL)。

## 边界与验证

两组不能合并排序；同一字母落在不同奇偶位置可能决定不同的等价类。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
