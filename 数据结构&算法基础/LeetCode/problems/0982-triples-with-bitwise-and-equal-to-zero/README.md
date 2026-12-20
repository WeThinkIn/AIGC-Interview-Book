# 982. 按位与为零的三元组

[力扣中国站原题](https://leetcode.cn/problems/triples-with-bitwise-and-equal-to-zero/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计按位与结果为零的有序下标三元组，允许下标相同。

## 对公共一位做超集计数和容斥

按值计频，逐位累加出包含指定掩码全部一位的元素个数 c。每个掩码对应 c³ 个三元组，按掩码中一的奇偶交替加减。

## 为什么成立

固定三元组，设其按位与有 r 个一。它在所有这些位的子集上各被统计一次，总系数为 (1−1)ʳ，只有 r 为零时系数为一。

## Python 3 实现

```python
class Solution:
    def countTriplets(self, nums):
        bits = max(nums).bit_length()
        size = 1 << bits
        count = [0] * size
        for x in nums:
            count[x] += 1
        step = 1
        while step < size:
            for start in range(0, size, 2 * step):
                for i in range(start, start + step):
                    count[i] += count[i + step]
            step *= 2
        answer = 0
        for mask, c in enumerate(count):
            if mask.bit_count() % 2:
                answer -= c**3
            else:
                answer += c**3
        return answer
```

时间为 O(n+b·2ᵇ)，辅助空间为 O(2ᵇ)。

## 边界与验证

b 是最大值的二进制位数，最多十六位。全零时只有空掩码，答案为 n³。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
