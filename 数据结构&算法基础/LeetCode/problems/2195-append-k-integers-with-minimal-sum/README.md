# 2195. 向数组中追加 K 个整数

[力扣中国站原题](https://leetcode.cn/problems/append-k-integers-with-minimal-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

向数组追加 k 个此前没有出现且互不相同的正整数，求追加部分的最小总和。

## 扩大候选上界并扣除已占用的整数

先假定使用一到 k。依次查看去重排序后的原有数字，每遇到一个落在当前候选范围内的数字，就将上界右移一并记录需要扣除的值。

## 为什么成立

最小总和由最小的 k 个缺失正整数构成。每排除一个被占用的数就扩展一位，直到剩余原有数字都超过上界，范围里恰好留下 k 个可用整数。

## Python 3 实现

```python
class Solution:
    def minimalKSum(self, nums, k):
        end = k
        removed = 0
        for x in sorted(set(nums)):
            if x > end:
                break
            end += 1
            removed += x
        return end * (end + 1) // 2 - removed
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

若扩展后刚好遇到下一个原有值，还要再次扩展。重复的原有值只排除一次。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
