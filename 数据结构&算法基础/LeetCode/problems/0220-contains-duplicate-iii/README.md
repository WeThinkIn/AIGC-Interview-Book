# 220. 存在重复元素 III

[力扣中国站原题](https://leetcode.cn/problems/contains-duplicate-iii/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/contains-duplicate-iii/submissions/764145240/)已核对 58/58 个用例。运行时间 78 ms，击败 **100.00%**，内存 39.9 MB，击败 5.03%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 按差值是否为零分别使用最近位置和相邻桶

差值为零时只查同值的最近位置。其他情况下，用差值上界加一作桶宽，在滑动窗口内查同桶和两个邻桶。

同桶整数之差严格小于桶宽，隔开一个桶的数之差一定超限。只有左右邻桶还需要单独比较。若先前没有返回，同桶最多保留一个元素。

时间为 期望 O(n)，辅助空间为 零差值 O(n)，其余 O(indexDiff)。负数要使用向下取整除法。先检查再删除最旧元素，才能覆盖下标距离恰等于上界的数对。

```python
class Solution:
    def containsNearbyAlmostDuplicate(self, nums, indexDiff, valueDiff):
        if not indexDiff:
            return False
        if valueDiff == 0:
            last = {}
            for i, x in enumerate(nums):
                if i - last.get(x, -indexDiff - 1) <= indexDiff:
                    return True
                last[x] = i
            return False
        width = valueDiff + 1
        bucket = {}
        for i, x in enumerate(nums):
            b = x // width
            if b in bucket:
                return True
            if b - 1 in bucket and x - bucket[b - 1] < width:
                return True
            if b + 1 in bucket and bucket[b + 1] - x < width:
                return True
            bucket[b] = x
            if i >= indexDiff:
                del bucket[nums[i - indexDiff] // width]
        return False
```

## 边界与验证

负数分桶需要向下取整，Python 的整除正好满足要求。先检查再删除能保留下标差恰好为 k 的合法配对。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 桶排序 · 有序集合 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
