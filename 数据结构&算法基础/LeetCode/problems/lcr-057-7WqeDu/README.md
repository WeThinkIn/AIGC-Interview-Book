# LCR 057. 存在重复元素 III

[力扣中国站原题](https://leetcode.cn/problems/7WqeDu/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找两个不同位置的元素，要求下标差不超过 k 且数值差不超过 t。

## 以允许差值加一为桶宽，维护最近 k 个数

把每个数字按宽度 t+1 做整除分桶，先检查当前桶，再检查相邻两桶。检查完成后放入当前值并移除过期数字。

## 为什么成立

同一桶内任意两数的差都不超过 t。相隔两桶以上的值至少相差 t+2，只有相邻桶需要逐值判断。在还没有找到答案时，每桶至多保存一个数。

## Python 3 实现

```python
class Solution:
    def containsNearbyAlmostDuplicate(self, nums, k, t):
        if k == 0:
            return False
        width = t + 1
        buckets = {}
        for i, x in enumerate(nums):
            key = x // width
            if (
                key in buckets
                or abs(x - buckets.get(key - 1, x + width)) <= t
                or abs(x - buckets.get(key + 1, x + width)) <= t
            ):
                return True
            buckets[key] = x
            if i >= k:
                del buckets[nums[i - k] // width]
        return False
```

时间为 期望 O(n)，辅助空间为 O(min(n,k))。

## 边界与验证

负数分桶需要向下取整，Python 的整除正好满足要求。先检查再删除能保留下标差恰好为 k 的合法配对。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 桶排序 · 有序集合 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
