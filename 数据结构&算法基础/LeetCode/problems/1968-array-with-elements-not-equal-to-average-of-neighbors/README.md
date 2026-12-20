# 1968. 构造元素不等于两相邻元素平均值的数组

[力扣中国站原题](https://leetcode.cn/problems/array-with-elements-not-equal-to-average-of-neighbors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

重排互不相同的整数，使任意内部元素都不等于左右邻居的平均值。

## 把奇数下标布置成严格局部峰值

依次处理奇数下标，使它成为自己与左右邻居中最大的值。比较左侧后再与右侧比较，需要时直接交换。

## 为什么成立

奇数位成为峰值后，与下一轮共享的偶数位只可能变小，因此旧峰值保持成立。每个内部点都严格大于或严格小于两个邻居，无法等于两者的平均值。

## Python 3 实现

```python
class Solution:
    def rearrangeArray(self, nums):
        out = nums[:]
        for i in range(1, len(out), 2):
            if out[i] < out[i - 1]:
                out[i], out[i - 1] = out[i - 1], out[i]
            if i + 1 < len(out) and out[i] < out[i + 1]:
                out[i], out[i + 1] = out[i + 1], out[i]
        return out
```

时间为 O(n)，辅助空间为 O(1) 不计结果副本。

## 边界与验证

依赖所有元素互异。最后一个奇数位可能没有右邻居，仍需处理左侧。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
