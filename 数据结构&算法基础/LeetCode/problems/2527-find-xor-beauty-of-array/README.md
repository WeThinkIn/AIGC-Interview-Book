# 2527. 查询数组异或美丽值

[力扣中国站原题](https://leetcode.cn/problems/find-xor-beauty-of-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

对全部有序三元组，先求前两个值的按位或，再与第三个值按位与，最后把所有结果异或起来。

## 两次利用对称性消去重复异或项

利用前两个下标互换后结果相同的性质，把不同下标的项成对消去。剩下前两个下标相等的项，再按剩余两个下标的对称性消一次，最后只需对原数组做异或。

## 为什么成立

异或中相同两项抵消。第一次剩下的每项是两个值的按位与，交换它们也不会改变结果。再次消去非对角项后，恰好只剩下三个下标都相等的项，每项就是原数自身。

## Python 3 实现

```python
from operator import xor
from functools import reduce


class Solution:
    def xorBeauty(self, nums):
        return reduce(xor, nums)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目枚举有序三元组并允许下标相等。若不包含对角项，化简方式会改变。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
