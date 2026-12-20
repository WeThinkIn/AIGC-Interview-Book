# 2917. 找出数组中的 K-or 值

[力扣中国站原题](https://leetcode.cn/problems/find-the-k-or-of-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2901-3000.md)

若某个二进制位在数组中至少有 k 个数取一，就将结果的该位置一。

## 独立统计每个二进制位达到阈值的次数

从低到高检查输入范围覆盖的三十一位。对每一位统计命中该掩码的数，达到 k 后立即停止这一位的扫描。

## 为什么成立

各个结果位相互独立。计数达到 k 后不会再减少，所以提前结束不会改变判定。

## Python 3 实现

```python
class Solution:
    def findKOr(self, nums, k):
        answer = 0
        for bit in range(31):
            mask = 1 << bit
            hits = 0
            for num in nums:
                if num & mask:
                    hits += 1
                    if hits == k:
                        answer |= mask
                        break
        return answer
```

时间为 O(31n)，辅助空间为 O(1)。

## 边界与验证

k 为一时等价于按位或，k 为数组长度时等价于按位与。重复元素要分别计数。

本地通过 1 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
