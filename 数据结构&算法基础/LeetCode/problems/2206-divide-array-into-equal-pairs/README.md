# 2206. 将数组划分成相等数对

[力扣中国站原题](https://leetcode.cn/problems/divide-array-into-equal-pairs/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

判断能否把整个数组划分成若干对，每一对里的两个值必须相同。

## 检查每个值的出现次数是否为偶数

先统计各个数字的出现次数，再检查所有计数能否整除二。

## 为什么成立

相同元素每对恰好消耗两个，故计数为偶数是必要条件。反过来每种值都能自行配完时，合并这些配对就得到完整划分。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def divideArray(self, nums):
        return all(count % 2 == 0 for count in Counter(nums).values())
```

时间为 O(n)，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

仅检查数组总长为偶数无法排除不同值分别出现奇数次的情况。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
