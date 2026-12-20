# LCR 079. 子集

[力扣中国站原题](https://leetcode.cn/problems/TVdhkn/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定互不重复的整数，列出全部子集，包含空集。

## 每读一个元素就把已有子集扩充一份

初始只有空集。读到 x 时先固定现有结果数量，再为每个已有子集追加一份含 x 的新列表。旧子集原样保留。

## 为什么成立

任意子集按是否包含 x 可以唯一分为两类。原来的结果覆盖不含 x 的部分，追加操作一一覆盖含 x 的部分。所有结果总共存放 n·2ⁿ⁻¹ 个元素。

## Python 3 实现

```python
class Solution:
    def subsets(self, nums):
        result = [[]]
        for x in nums:
            size = len(result)
            for i in range(size):
                result.append(result[i] + [x])
        return result
```

时间为 O(n·2ⁿ)，辅助空间为 O(1) 不含输出。

## 边界与验证

不能对正在不断增长的列表直接做无限制迭代。固定原长度可防止本轮新增的集合再次加入同一个 x。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
