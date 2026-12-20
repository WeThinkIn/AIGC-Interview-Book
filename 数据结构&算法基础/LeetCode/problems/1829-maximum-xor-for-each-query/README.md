# 1829. 每个查询的最大异或值

[力扣中国站原题](https://leetcode.cn/problems/maximum-xor-for-each-query/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每轮为当前数组选一个限定范围内的数使总异或最大，随后删除末项，求依次选择的数。

## 把每个前缀异或在指定宽度内取反

从全一掩码出发逐项异或，依次保存各非空前缀的最优值，再反转成删尾查询的顺序。

## 为什么成立

限制位宽内的最大结果是每一位都为一。把已有异或值与全一掩码异或就能构造唯一补数，前缀从长到短恰好对应每次删尾后的数组。

## Python 3 实现

```python
class Solution:
    def getMaximumXor(self, nums, maximumBit):
        mask = (1 << maximumBit) - 1
        out = []
        for x in nums:
            mask ^= x
            out.append(mask)
        out.reverse()
        return out
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

取反必须限制在指定宽度内，直接使用无限位带符号取反会得到负数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
