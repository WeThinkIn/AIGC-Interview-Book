# 2425. 所有数对的异或和

[力扣中国站原题](https://leetcode.cn/problems/bitwise-xor-of-all-pairings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

把两个数组中任取一项形成的所有异或值再求异或，返回最终结果。

## 按另一数组长度的奇偶消去重复异或

第一组的每一项都参与第二组长度这么多次，只有这个长度为奇数时才异或第一组。另一组对称处理。

## 为什么成立

异或满足交换律和结合律。同一个操作数出现偶数次会全部相消，奇数次则只剩一份，展开所有配对后可直接按出现次数归并。

## Python 3 实现

```python
from functools import reduce
from operator import xor


class Solution:
    def xorAllNums(self, nums1, nums2):
        ans = 0
        if len(nums1) % 2:
            ans ^= reduce(xor, nums2)
        if len(nums2) % 2:
            ans ^= reduce(xor, nums1)
        return ans
```

时间为 O(n + m)，辅助空间为 O(1)。

## 边界与验证

两组长度都为偶数时结果为零。元素本身重复也会由异或运算自动处理。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 脑筋急转弯 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
