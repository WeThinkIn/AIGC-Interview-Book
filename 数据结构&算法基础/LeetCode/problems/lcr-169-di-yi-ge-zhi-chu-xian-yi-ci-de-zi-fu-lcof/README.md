# LCR 169. 招式拆解 II

[力扣中国站原题](https://leetcode.cn/problems/di-yi-ge-zhi-chu-xian-yi-ci-de-zi-fu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在只含小写字母的序列中找第一个只出现一次的字符。

## 利用字符首次出现顺序检查频次

用 Counter 统计字符出现次数，保留第一次遇到各字符的顺序。依次检查键和频次，找到计数为一的第一个键就返回。

## 为什么成立

Python 的计数字典按首次插入顺序保留键，后续增加计数不会改变次序。因此第一个只出现一次的键就是原串最靠前的单次字符。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def dismantlingAction(self, arr):
        count = Counter(arr)
        return next((ch for ch, times in count.items() if times == 1), " ")
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

找不到时返回一个空格字符，不能返回空字符串。字符种类只有二十六种。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
